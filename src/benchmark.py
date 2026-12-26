from pathlib import Path
from importlib.metadata import version
import gzip, hashlib, json, os, sys, time
for variable in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[variable]='1'
import numpy as np
import pandas as pd
from pymatgen.core import Composition
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
CACHE = ROOT / 'raw'
CONFIGS = [('ridge', .1), ('ridge', 10), ('trees', 1), ('trees', 5)]
METHODS = ['rms', 'graph', 'spectrum', 'inner']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(name, provenance):
    path = CACHE / (name + '.json.gz')
    meta = json.loads((ROOT / 'data' / 'datasets.json').read_text())[name]
    assert digest(path) == meta['hash']
    provenance[name] = [meta['url'], meta['hash']]
    with gzip.open(path) as stream:
        raw = json.load(stream)
    return pd.DataFrame(raw['data'], columns=raw['columns'])


def prepare():
    provenance = {lib:version(lib) for lib in ['numpy','scipy','scikit-learn','pymatgen','matminer','pandas']}
    elastic = source('elastic_tensor_2015', provenance)
    gaps = source('expt_gap_kingsbury', provenance)
    path = CACHE / 'MP_materials_formulas_bandgap_forme.csv'
    assert digest(path)=='1f9a3c8c5b8907192e076eb0a69a89e8521ae23525ebf98f81f3e341a70f6818'
    provenance['MP'] = [path.name, digest(path)]
    mp = pd.read_csv(path, usecols=['material_id','pretty_formula','band_gap'])
    matched = gaps.merge(mp,left_on='likely_mpid',right_on='material_id',validate='m:1',how='left')
    rows = []
    for task, frame in [('K', elastic), ('G', elastic), ('gap', matched)]:
        for index, row in frame.iterrows():
            comp = Composition(row.formula).fractional_composition
            family = '-'.join(sorted(elem.symbol for elem in comp))
            record = dict(task=task,index=index,formula=row.formula,mpid=row.material_id,family=family,
                          key='|'.join(f'{elem.symbol}:{comp[elem]:.9f}' for elem in sorted(comp,key=str)),status='ok')
            rows.append(record)
            if task == 'gap':
                if pd.isna(row.band_gap):
                    record['status']='unmatched'; continue
                if not comp.almost_equals(Composition(row.pretty_formula).fractional_composition,rtol=0,atol=1e-8):
                    record['status']='formula_mismatch'; continue
                gap = row.band_gap
                record.update(target=row.expt_gap,h1=gap,h2=1.5*gap,h3=gap+.5*(gap>0))
            else:
                if len(comp)<2:
                    record['status']='element'; continue
                prop = 'bulk_modulus' if task=='K' else 'rigidity_modulus'
                values = np.array([getattr(elem,prop) for elem in comp],float)
                if not np.all(np.isfinite(values)&(values>0)):
                    record['status']='elemental_data_missing_or_nonpositive'; continue
                weights = np.array([comp[elem] for elem in comp])
                record.update(target=row[task+'_VRH'],h1=weights@values,h2=1/(weights@(1/values)),
                              h3=np.exp(weights@np.log(values)))
    data = pd.DataFrame(rows)
    valid = data.status=='ok'
    repeated = data.loc[valid].duplicated(['task','key'],keep=False)
    data.loc[repeated[repeated].index,'status']='multiple_records'
    data.to_csv(OUT.parent/'data'/ 'screening.csv',index=False)
    print(data.groupby(['task','status']).size())
    usable = data[data.status=='ok'].copy()
    assert np.isfinite(usable[['target','h1','h2','h3']]).all().all()
    assert not usable.duplicated(['task','mpid']).any()
    usable.to_csv(OUT.parent/'data'/ 'inputs.csv',index=False)
    provenance['input_sha256'] = digest(OUT.parent/'data'/ 'inputs.csv')
    (OUT.parent/'data'/ 'provenance.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False))


def design(frame):
    features = np.zeros((len(frame),118))
    for index, formula in enumerate(frame.formula):
        for elem, fraction in Composition(formula).fractional_composition.items():
            features[index,elem.Z-1] = fraction
    return features, np.column_stack([np.zeros(len(frame)),frame[['h1','h2','h3']]])


def graph_score(features, residual):
    scales = features.std(axis=0)
    normed = features[:,scales>0]/scales[scales>0]
    dist = cdist(normed,normed,'cosine')
    np.fill_diagonal(dist,np.inf)
    near = np.argsort(dist,axis=1,kind='stable')[:,:10]
    mask = np.zeros_like(dist,bool)
    mask[np.arange(len(dist))[:,None],near] = True
    left,right = np.where(np.triu(mask|mask.T,1))
    scale = dist[np.arange(len(dist)),near[:,-1]]
    assert scale.min()>0
    weights = np.exp(-dist[left,right]**2/(scale[left]*scale[right]))
    iqr = np.diff(np.quantile(residual,[.25,.75],axis=0),axis=0)[0]
    spread = iqr if iqr.min()>0 else residual.std(axis=0)
    assert spread.min()>0
    return np.average(((residual[left]-residual[right])/spread)**2,axis=0,weights=weights)


def spectral_score(features,residual,alpha):
    centered = features-features.mean(axis=0)
    response = residual-residual.mean(axis=0)
    vectors, singular, _ = np.linalg.svd(centered,full_matrices=False)
    retained = singular**2/(singular**2+alpha)
    filtered = response-vectors@(retained[:,None]*(vectors.T@response))
    reference = Ridge(alpha=alpha).fit(features,residual).predict(features)
    np.testing.assert_allclose(residual-reference,filtered,atol=1e-8)
    return np.mean(filtered**2,axis=0)/(1-(1+retained.sum())/len(features))**2


def predict(train_x, train_y, train_h, query_x, query_h, kind, param, seed):
    def fit(features, target, query):
        estimator = Ridge(alpha=param) if kind=='ridge' else ExtraTreesRegressor(
            n_estimators=32,min_samples_leaf=param,random_state=seed,n_jobs=1)
        return estimator.fit(features,target).predict(query)
    residuals = train_y[:,None]-train_h
    if kind=='ridge':
        return fit(train_x,residuals,query_x)+query_h
    return np.column_stack([fit(train_x,target,query_x) for target in residuals.T])+query_h


def choose(features, target, priors, families, kind, param, seed):
    residual = target[:,None]-priors
    start = time.perf_counter()
    rms = np.mean(residual**2,axis=0)**.5
    stamp = time.perf_counter()
    graph = graph_score(features,residual)
    after_graph = time.perf_counter()
    spectrum = spectral_score(features,residual,param if kind=='ridge' else 1.)
    after_spec = time.perf_counter()
    errors = np.empty_like(priors)
    for inner,(fit,check) in enumerate(GroupKFold(3).split(features,groups=families)):
        assert not set(families[fit])&set(families[check])
        errors[check] = predict(features[fit],target[fit],priors[fit],features[check],priors[check],
                                kind,param,seed+inner+1)-target[check,None]
    scores = np.stack([rms,graph,spectrum,np.mean(errors**2,axis=0)])
    assert np.isfinite(scores).all()
    return scores,np.diff([start,stamp,after_graph,after_spec,time.perf_counter()])


def validate():
    data = pd.read_csv(OUT.parent/'data'/ 'inputs.csv')
    assert digest(OUT.parent/'data'/ 'inputs.csv')==json.loads((OUT.parent/'data'/ 'provenance.json').read_text())['input_sha256']
    rows,decisions,points,timing = [],[],[],[]
    for task,frame in data.groupby('task'):
        features,priors = design(frame)
        target = frame.target.to_numpy()
        families = frame.family.to_numpy()
        for fold,(train,test) in enumerate(GroupKFold(5).split(features,groups=families)):
            assert not set(families[train])&set(families[test])
            for kind,param in CONFIGS:
                iqr = np.diff(np.quantile(target[train,None]-priors[train],[.25,.75],axis=0),axis=0)
                fields = dict(task=task,fold=fold,kind=kind,param=param,graph_scale='IQR' if iqr.min()>0 else 'SD')
                seed = 12600+fold*10
                scores,seconds = choose(features[train],target[train],priors[train],families[train],kind,param,seed)
                timing.append(dict(**fields,**dict(zip(METHODS,seconds))))
                picks = scores.argmin(axis=1)
                predictions = predict(features[train],target[train],priors[train],features[test],priors[test],kind,param,seed)
                augmented = np.column_stack([features,priors[:,1:]/(1 if task=='gap' else 100)])
                enriched = predict(augmented[train],target[train],priors[train,:1],augmented[test],priors[test,:1],kind,param,seed)
                actual = target[test]
                variance = target[train].var()
                mse = np.mean((predictions-actual[:,None])**2,axis=0)
                feature_mse = np.mean((enriched[:,0]-actual)**2)
                for position,index in enumerate(test):
                    points.append(dict(**fields,mpid=frame.mpid.iloc[index],family=families[index],truth=actual[position],
                                       feature=enriched[position,0],**dict(zip(['direct','p1','p2','p3'],predictions[position]))))
                for arm in range(4):
                    rows.append(dict(**fields,arm=arm,n=len(test),train_variance=variance,mse=mse[arm],
                                     feature_mse=feature_mse,gain=mse[0]-mse[arm],**dict(zip(METHODS,scores[:,arm]))))
                for method,score,pick in zip(METHODS,scores,picks):
                    gain = score[0]-score[1:]
                    observed = mse[0]-mse[1:]
                    decisions.append(dict(**fields,method=method,pick=pick,oracle=mse.argmin(),
                        regret=(mse[pick]-mse.min())/variance,relative_gain=(mse[0]-mse[pick])/variance,
                        rank=spearmanr(score,mse).statistic,hit=int(pick==mse.argmin()),
                        sign_correct=int(np.sum(np.sign(gain)==np.sign(observed))),
                        gain_mae=np.mean(abs(gain-observed))/variance if method in ['spectrum','inner'] else np.nan))
            print(task,fold,len(test),flush=True)
    for name,records in [('scores',rows),('decisions',decisions),('predictions',points),('timings',timing)]:
        pd.DataFrame(records).to_csv(OUT/(name+'.csv'),index=False)
    summary = pd.DataFrame(decisions).groupby(['task','kind','method']).agg(
        regret=('regret','mean'),gain=('relative_gain','mean'),correct=('sign_correct','sum'),
        first=('hit','sum'),rank=('rank','mean'),gain_mae=('gain_mae','mean'))
    print(summary);summary.to_csv(OUT/'summary.csv')


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Do not disable assertions')
    OUT.mkdir(exist_ok=True)
    {'prepare':prepare,'validate':validate}[sys.argv[1]]()
