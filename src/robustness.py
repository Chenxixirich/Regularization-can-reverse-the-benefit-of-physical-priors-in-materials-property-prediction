from benchmark import OUT, np, pd, design, GroupKFold
from paths import path


def repeated(frame, features, response, grid):
    group, inverse = np.unique(frame.family, return_inverse=True)
    rows = []
    for seed in range(20):
        split = np.random.default_rng(20261226+seed).permutation(len(group))[inverse] % 5
        predictions = np.empty((len(grid), len(frame), 2))
        for fold in range(5):
            train, test = split != fold, split == fold
            predictions[:,test],_ = path(features[train],response[train],features[test],grid)
        rmse = np.sqrt(((predictions-response)**2).mean(axis=1))
        for penalty, (direct,residual) in zip(grid,rmse):
            rows.append(dict(seed=20261226+seed,alpha=penalty,direct=direct,residual=residual,gain=direct-residual))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'repeated.csv',index=False)
    print(table[np.isclose(table.alpha,0.1)|np.isclose(table.alpha,10)].groupby('alpha').gain.agg(['min','median','max']))
    print('Repeated brackets',table[table.gain>0].groupby('seed').alpha.min().describe())


def main():
    data=pd.read_csv(OUT.parent/'data/inputs.csv')
    grid=np.geomspace(.01,100,81)
    records=[]; coefs=[]; partitions=[]
    for task,frame in data.groupby('task'):
        features,priors=design(frame)
        response=frame.target.to_numpy()[:,None]-priors
        families=frame.family.to_numpy()
        for fold,(train,test) in enumerate(GroupKFold(5).split(features,groups=families)):
            inner_losses=np.zeros((len(grid),4))
            for fit,valid in GroupKFold(3).split(features[train],groups=families[train]):
                fit,valid=train[fit],train[valid]
                assert set(families[fit]).isdisjoint(families[valid])
                pred,_=path(features[fit],response[fit],features[valid],grid)
                inner_losses+=((pred-response[valid])**2).sum(axis=1)
            selected=inner_losses.argmin(axis=0)
            pred,_=path(features[train],response[train],features[test],grid)
            error=pred-response[test]
            for position in test:
                partitions.append(dict(task=task,index=frame.iloc[position]['index'],fold=fold,family=families[position]))
            for arm,idx in enumerate(selected):
                records.append(dict(task=task,fold=fold,arm=arm,n=len(test),penalty=grid[idx],mse=(error[idx,:,arm]**2).mean()))
            if task=='K':
                direct=error[:,:,0]
                residual=error[:,:,2]
                correction=residual-direct
                for idx,alpha in enumerate(grid):
                    align=-2*(direct[idx]*correction[idx]).mean()
                    magnitude=(correction[idx]**2).mean()
                    gain=(direct[idx]**2-residual[idx]**2).mean()
                    np.testing.assert_allclose(align-magnitude,gain,atol=1e-10)
                    coefs.append(dict(fold=fold,alpha=alpha,align=align,magnitude=magnitude,gain=gain))
        if task=='K':repeated(frame,features,response[:,[0,2]],grid)
    table=pd.DataFrame(records)
    table.to_csv(OUT/'nested.csv',index=False)
    pd.DataFrame(coefs).to_csv(OUT/'heldout_balance.csv',index=False)
    pd.DataFrame(partitions).to_csv(OUT/'folds.csv',index=False)
    summary=table.assign(sse=table.n*table.mse).groupby(['task','arm'])[['sse','n']].sum()
    print(np.sqrt(summary.sse/summary.n).unstack())


if __name__=='__main__':
    main()
