from benchmark import OUT, np, pd, design, GroupKFold
from paths import path


def main():
    grid=np.geomspace(.01,100,81)
    inputs=pd.read_csv(OUT.parent/'data/inputs.csv')
    records=[]
    for task,frame in inputs.groupby('task'):
        features,priors=design(frame)
        response=frame.target.to_numpy()[:,None]-priors
        families=frame.family.to_numpy()
        for fold,(train,test) in enumerate(GroupKFold(5).split(features,groups=families)):
            assert not set(families[train])&set(families[test])
            risk=np.zeros((len(grid),4))
            for fit,valid in GroupKFold(3).split(features[train],groups=families[train]):
                fit,valid=train[fit],train[valid]
                prediction,_=path(features[fit],response[fit],features[valid],grid*len(fit)/len(train))
                risk+=((prediction-response[valid])**2).sum(axis=1)/len(train)
            for arm in [1,2,3]:
                for position,penalty in enumerate(grid):
                    records.append(dict(task=task,fold=fold,arm=arm,alpha=penalty,scaled=risk[position,0]-risk[position,arm]))
    normalized=pd.DataFrame(records)
    normalized.to_csv(OUT/'normalized.csv',index=False)
    base=pd.read_csv(OUT/'ridge_paths.csv')
    assert base[['task','fold','arm']].equals(normalized[['task','fold','arm']])
    np.testing.assert_allclose(base.alpha,normalized.alpha)
    base['scaled']=normalized.scaled
    rows=[]
    for (task,arm),frame in base.groupby(['task','arm']):
        item=dict(task=task,arm=arm)
        for field in ['test','spectrum','inner','scaled']:
            changes=np.flatnonzero(np.diff(np.signbit(frame.groupby('alpha')[field].mean().to_numpy())))
            assert len(changes)<=1
            item[field]=int(changes[0]) if len(changes) else None
        rows.append(item)
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'locations.csv',index=False)
    print(table.to_string(index=False))


if __name__=='__main__':main()
