from itertools import product
from benchmark import OUT, METHODS, design, choose, pd, np


def boundary():
    modes = np.arange(1,13,dtype=float)
    rows=[]
    for size, penalty, learner in product([16,64,256],[.1,1,10],['decay','flat','reverse']):
        spectrum = {'decay':modes**-2,'flat':np.ones_like(modes),'reverse':(13-modes)**-2}[learner]
        basis = np.sqrt(2)*np.cos(np.pi*(np.arange(size)[:,None]+.5)*modes/size)
        features = basis*np.sqrt(spectrum)
        loss_filter = penalty/(size*spectrum+penalty)
        signal = basis[:,0]+.35*basis[:,5]
        direct = loss_filter[0]**2+(.35*loss_filter[5])**2
        for mode,amplitude,noise in product([1,6,12],[.1,.2,.4,.8],[0.,.1]):
            residual = amplitude*basis[:,mode-1]
            prior = signal-residual
            cutoff = np.sqrt(direct)/loss_filter[mode-1]
            expected = direct-(loss_filter[mode-1]*amplitude)**2
            delta = np.random.default_rng(size).normal(size=size)*noise
            responses = np.column_stack([signal+delta,signal+delta-prior,signal-delta,signal-delta-prior])
            fitted = features@np.linalg.solve(features.T@features+penalty*np.eye(12),features.T@responses)
            fitted[:,1::2]+=prior[:,None]
            risks = np.mean((fitted-signal[:,None])**2,axis=0)
            observed = np.mean(risks[::2]-risks[1::2])
            assert (observed>0)==(amplitude<cutoff)
            rows.append(dict(size=size,penalty=penalty,learner=learner,mode=mode,amplitude=amplitude,
                             noise=noise,cutoff=cutoff,observed=observed,expected=expected))
    grid=pd.DataFrame(rows)
    assert len(grid)==648 and abs(grid.observed-grid.expected).max()<1e-11
    grid.to_csv(OUT/'grid.csv',index=False)
    return ['648 grid checks, maximum difference %.4g'%abs(grid.observed-grid.expected).max(),
            grid.query('size==64 and penalty==1 and amplitude==0.4 and noise==0')[['learner','mode','cutoff','observed']].to_string(index=False)]


def stress_test(points,scores):
    intervals=[]
    for (task,kind,param),frame in points.groupby(['task','kind','param']):
        rng=np.random.default_rng(20261226)
        errors=frame[['direct','p1','p2','p3','feature']].sub(frame.truth,axis=0)**2
        sums=errors.groupby(frame.family).sum()
        count=frame.groupby('family').size().values
        values=sums.to_numpy()
        draws=[]
        for batch in range(40):
            sampled=rng.integers(len(count),size=(50,len(count)))
            draws.append(np.sqrt(values[sampled].sum(axis=1)/count[sampled].sum(axis=1)[:,None]))
        boot=np.vstack(draws)
        full=np.sqrt(errors.mean())
        jack=np.sqrt((values.sum(axis=0)-values)/(count.sum()-count)[:,None])
        for index,arm in enumerate(errors.columns[1:],1):
            lower,upper=np.quantile(boot[:,0]-boot[:,index],[.025,.975])
            delta=jack[:,0]-jack[:,index]
            intervals.append(dict(task=task,kind=kind,param=param,arm=arm,rmse_gain=full.direct-full[arm],
                                  lower=lower,upper=upper,jack_min=delta.min(),jack_max=delta.max()))
    intervals=pd.DataFrame(intervals)
    intervals.to_csv(OUT/'system_bootstrap.csv',index=False)
    logs=[intervals.query("task=='K' and kind=='ridge' and arm=='p2'").to_string(index=False)]
    sensitivity=[]
    for key,table in scores.groupby(['task','kind','param','fold']):
        for subset in ['prior_only','all']:
            eligible=table[table.arm>0] if subset=='prior_only' else table
            for method in METHODS:
                selected=eligible.loc[eligible[method].idxmin()]
                sensitivity.append(dict(task=key[0],kind=key[1],param=key[2],fold=key[3],subset=subset,
                    method=method,regret=(selected.mse-eligible.mse.min())/selected.train_variance))
    sensitivity=pd.DataFrame(sensitivity)
    sensitivity.to_csv(OUT/'candidate_sensitivity.csv',index=False)
    logs.append(sensitivity.groupby(['subset','method']).regret.mean().unstack().to_string())
    return logs


def audit():
    data=pd.read_csv(OUT.parent/'data'/ 'inputs.csv')
    points=pd.read_csv(OUT/'predictions.csv')
    scores=pd.read_csv(OUT/'scores.csv')
    decisions=pd.read_csv(OUT/'decisions.csv')
    assert len(points)==len(data)*4 and len(decisions)==len(scores)==240
    assert not points.duplicated(['task','kind','param','mpid']).any()
    assert points.groupby(['task','family']).fold.nunique().max()==1
    logs=[data.groupby('task').agg(records=('mpid','size'),systems=('family','nunique')).to_string()]
    fields=['task','fold','kind','param']
    for key,frame in points.groupby(fields):
        task,fold,kind,param=key
        subset=data[data.task==task].set_index('mpid')
        np.testing.assert_allclose(frame.truth,subset.loc[frame.mpid,'target'])
        train=subset[~subset.index.isin(frame.mpid)]
        assert not set(frame.family)&set(train.family)
        truth=frame.truth.to_numpy()[:,None]
        losses=((frame[['direct','p1','p2','p3','feature']].values-truth)**2).mean(axis=0)
        table=scores.set_index(fields).sort_index().loc[key].sort_values('arm')
        np.testing.assert_allclose(losses[:4],table.mse)
        np.testing.assert_allclose(losses[4],table.feature_mse)
        selection=decisions.set_index(fields).sort_index().loc[key].set_index('method')
        for rule in METHODS:
            best=np.argmin(table[rule].values)
            assert best==selection.loc[rule,'pick']
            np.testing.assert_allclose((losses[best]-losses[:4].min())/train.target.var(ddof=0),
                                       selection.loc[rule,'regret'],atol=1e-11)
        if fold==0:
            poisoned=subset.copy()
            poisoned.loc[frame.mpid,'target']=np.nan
            features,priors=design(poisoned)
            keep=poisoned.target.notna().values
            recalculated,_=choose(features[keep],poisoned.target.values[keep],priors[keep],
                                  poisoned.family.values[keep],kind,int(param) if kind=='trees' else param,12600)
            np.testing.assert_allclose(table[METHODS].values.T,recalculated,atol=1e-9)
    logs.append('60 settings checked; masked-label reruns agreed in all 12 first-fold settings.')
    logs.append(decisions.groupby('method').agg(hit=('hit','sum'),sign=('sign_correct','sum'),
                 rank=('rank','mean'),regret=('regret','mean'),gain_mae=('gain_mae','mean')).to_string())
    logs.append(decisions.groupby(['task','kind','method']).regret.mean().unstack().to_string())
    logs.append(decisions.groupby(['graph_scale','method']).regret.agg(['mean','size']).to_string())
    gains=scores[scores.arm!=0].pivot(index=['task','fold','arm'],columns=['kind','param'],values='gain')
    gains['switch']=(gains.min(axis=1)<0)&(gains.max(axis=1)>0)
    gains.to_csv(OUT/'switches.csv')
    logs.append(gains.groupby(level='task')['switch'].sum().to_string())
    logs.append('Always positive %d/180'%int((scores.gain>0).sum()))
    logs.append(pd.read_csv(OUT/'timings.csv').groupby('kind')[METHODS].median().to_string())
    results=[]
    for key,frame in points.groupby(['task','kind','param']):
        errors=frame[['direct','p1','p2','p3','feature']].sub(frame.truth,axis=0)
        results.append(dict(zip(['task','kind','param'],key),**np.sqrt((errors**2).mean()).to_dict()))
    comparison=pd.DataFrame(results)
    comparison.to_csv(OUT/'features.csv',index=False)
    logs.append(comparison.to_string(index=False))
    return logs+stress_test(points,scores)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Do not disable assertions')
    report='\n\n'.join(boundary()+audit())
    (OUT/'audit.txt').write_text(report)
    print(report)
