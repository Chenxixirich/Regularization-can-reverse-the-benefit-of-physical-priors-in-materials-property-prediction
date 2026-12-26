from benchmark import OUT, design, np, pd, GroupKFold


def path(features,response,query,alphas):
    centre=features.mean(0)
    mean=response.mean(0)
    left,values,right=np.linalg.svd(features-centre,full_matrices=False)
    proj=left.T@(response-mean)
    retention=values**2/(values**2+alphas[:,None])
    estimate=(query-centre)@right.T
    coeff=values/(values**2+alphas[:,None])
    predicted=np.einsum('ij,aj,jk->aik',estimate,coeff,proj,optimize=True)+mean
    raw=((response-mean)**2).sum(axis=0)-(retention*(2-retention))@(proj**2)
    gcv=raw/len(features)/(1-(retention.sum(axis=1)+1)/len(features))[:,None]**2
    return predicted,gcv


def signs(gain,grid):
    change=np.where(np.diff(np.signbit(gain)))[0]
    return ';'.join(f'{grid[index]:.5g} to {grid[index+1]:.5g}' for index in change) or 'none'


def main():
    data=pd.read_csv(OUT.parent/'data'/ 'inputs.csv')
    summary=[];records=[]
    grid=np.geomspace(.01,100,81)
    for task,frame in data.groupby('task'):
        features,priors=design(frame)
        response=frame.target.to_numpy()[:,None]-priors
        families=frame.family.values
        for fold,(train,test) in enumerate(GroupKFold(5).split(features,groups=families)):
            inner_losses=np.zeros((len(grid),4))
            for fit,valid in GroupKFold(3).split(features[train],groups=families[train]):
                fit,valid=train[fit],train[valid]
                pred,_=path(features[fit],response[fit],features[valid],grid)
                inner_losses+=((pred-response[valid])**2).sum(axis=1)/len(train)
            predictions,scores=path(features[train],response[train],features[test],grid)
            losses=((predictions-response[test])**2).mean(axis=1)
            for arm in [1,2,3]:
                for index,alpha in enumerate(grid):
                    records.append(dict(task=task,fold=fold,arm=arm,alpha=alpha,n=len(test),
                        direct=losses[index,0],prior=losses[index,arm],test=losses[index,0]-losses[index,arm],
                        inner=inner_losses[index,0]-inner_losses[index,arm],spectrum=scores[index,0]-scores[index,arm]))
    table=pd.DataFrame(records)
    cross=pd.read_csv(OUT/'scores.csv').query("kind=='ridge' and arm!=0")
    for item in cross.itertuples():
        part=table[(table.task==item.task)&(table.arm==item.arm)&(table.fold==item.fold)&np.isclose(table.alpha,item.param)]
        np.testing.assert_allclose(part.prior,[item.mse],atol=1e-8)
    table.to_csv(OUT/'ridge_paths.csv',index=False)
    for (task,arm),group in table.groupby(['task','arm']):
        averaged=group.groupby('alpha')[['test','inner','spectrum']].mean()
        summary.append(dict(task=task,arm=arm,**{name:signs(averaged[name].values,grid) for name in averaged},
                     **{name+'_rate':np.mean(group[name]*group.test>0) for name in ['inner','spectrum']}))
    result=pd.DataFrame(summary)
    result.to_csv(OUT/'crossings.csv',index=False)
    print(result.to_string(index=False))


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Do not disable assertions')
    main()
