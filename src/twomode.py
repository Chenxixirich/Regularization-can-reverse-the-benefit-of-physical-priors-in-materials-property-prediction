from benchmark import OUT as results, ROOT, np, pd
figures=ROOT/"source_data"

def model():
    count=64
    amplitude=.4
    target=np.array([1.,.35])
    modes=np.array([1.,6.])
    basis=np.sqrt(2)*np.cos(np.pi*(np.arange(count)[:,None]+.5)*modes/count)
    spectra={'Low preferred':modes**-2,'Equal':np.ones(2),'High preferred':(13-modes)**-2}
    diff=np.sqrt(amplitude**2-target[1]**2)
    critical=count*(diff-1/36)/(1-diff)
    grid=np.unique(np.r_[np.geomspace(.1,50,201),1.,critical])
    records=[]
    for label,values in spectra.items():
        features=basis*np.sqrt(values)
        for panel,settings in [('a',[(1.,share) for share in np.linspace(0,1,101)]),
                               ('b',[(penalty,1.) for penalty in grid] if label=='Low preferred' else [])]:
            for penalty,share in settings:
                residual=amplitude*np.sqrt([1-share,share])
                weight=(penalty/(penalty+count*values))**2
                expected=weight@(target**2-residual**2)
                responses=basis@np.column_stack([target,residual])
                estimate=features@np.linalg.solve(features.T@features+penalty*np.eye(2),features.T@responses)
                risks=np.mean((estimate-responses)**2,axis=0)
                records.append(dict(panel=panel,learner=label,penalty=penalty,share=share,
                                    direct=risks[0],residual=risks[1],gain=risks[0]-risks[1],expected=expected))
    data=pd.DataFrame(records)
    np.testing.assert_allclose(data.gain,data.expected,rtol=0,atol=1e-13)
    left=data.query("panel=='a'");right=data.query("panel=='b'")
    assert abs(right.gain[right.penalty==critical].item())<1e-13
    assert (right.gain[right.penalty<critical]<0).all() and (right.gain[right.penalty>critical]>0).all()
    historical=pd.read_csv(results/'grid.csv').query('size==64 and amplitude==0.4 and penalty==1 and noise==0')
    for label,old in zip(spectra,['decay','flat','reverse']):
        part=left[left.learner==label]
        reference=historical[historical.learner==old].sort_values('mode').observed.iloc[:2]
        np.testing.assert_allclose(part.gain.iloc[[0,-1]],reference,atol=1e-13,rtol=0)
    print('Two-mode crossing',critical,'max error',abs(data.gain-data.expected).max())
    data.to_csv(figures/'two_modes.csv',index=False)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Do not disable assertions')
    model()
