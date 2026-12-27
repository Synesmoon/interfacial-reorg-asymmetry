"""Exploratory state holdout. Population inputs at two outer states, independent fit to two inner states.
Replica exchange links states, so resample all four together. No local energy data in predictor."""
from analyse import D,E,b,np,pd,mbar,weights,resampler,expit,logit,simpson
A,L,U,H=E[1:]
v=np.linspace(L,U,65)
def stats(g,smooth=0):
    # Inputs are unweighted counts of d > 6 Angstrom. The inner states are excluded.
    outside=g[g.eta.isin([A,H])]
    q=outside.groupby('eta').d.agg(['size',lambda d:(d>6).sum()]).values
    p=(q[:,1]+smooth)/(q[:,0]+2*smooth)
    edge=np.any((p==1)|(p==0))
    u=np.full_like(v,np.nan) if edge else expit(np.interp(v,[A,H],logit(p)))
    delta=np.nan if edge else np.diff(logit(p))[0]/b/(H-A)
    lin=np.interp(v,[A,H],p)
    change=np.diff(p)[0]/(H-A)
    link=b*delta**2*u*(1-u)
    linear=(change**2/b)/(lin*(1-lin)) if change else np.zeros_like(v)
    test=g[g.eta.isin([L,U])]
    x=test.eps.to_numpy(); h=(test.d.to_numpy()>6)*1.
    z,n,f,w,den=mbar(x,test.eta)
    W=weights(v,x,den)
    a=W@h
    mix=b*(W@(h*x)-a*(W@x))**2/np.maximum(a*(1-a),1e-15)
    out=dict(countA=q[0,1],countH=q[-1,1],n=q[0,0],pA=p[0],pH=p[1],delta=delta)
    for lbl,y,m in [('logit',u,link),('linear',lin,linear),('test',a,mix)]:
        out.update({lbl+'L':y[0],lbl+'U':y[-1],lbl+'R':simpson(v*m,x=v),lbl+'F':simpson((1-v)*m,x=v)})
    for k in 'LURF':
        out['error'+k]=out['logit'+k]-out['test'+k]
    return out
if __name__=='__main__':
    t=pd.read_csv(D/'paired.csv.gz')
    rows=[]; boot=[]; cv=[]
    for i,z in enumerate('BMI'):
        g=t[(t.region==z)&(t.eta>=A)].reset_index(drop=True)
        draw=resampler(g,5,251226+i)
        x=stats(g)
        assert np.isfinite(x['delta'])
        rows.append(dict(region=z,**x))
        for a in range(3):
            cv.append(dict(region=z,group=a,**stats(g[g.a!=a],.5)))
        raw=pd.DataFrame([stats(draw(),.5) for _ in range(600)])
        raw.to_csv(D/f'{z}_holdout_boot.csv',index=False)
        boot.append(pd.DataFrame(dict(region=z,central=stats(g,.5),lo=raw.quantile(.025),hi=raw.quantile(.975))))
    r=pd.DataFrame(rows)
    r.to_csv(D/'holdout.csv',index=False)
    pd.DataFrame(cv).to_csv(D/'holdout_omit_group.csv',index=False)
    pd.concat(boot).to_csv(D/'holdout_sensitivity.csv')
    print(r.T)
    for model in ['logit','linear']:
        for ks in ['LU','R','F']:
            errors=np.r_[[r[model+k]-r['test'+k] for k in ks]]
            print(model,ks,'MAE,RMSE',abs(errors).mean(),np.sqrt((errors**2).mean()))
    print(pd.concat(boot).loc[['logitR','testR','errorR','errorF']])
