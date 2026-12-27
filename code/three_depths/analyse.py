"""Mid-depth and independent B/I analysis. Run from any folder with numpy, scipy and pandas."""
from pathlib import Path
import os,json,sys
for v in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='1'
import numpy as np,pandas as pd
from scipy.special import expit,logit,logsumexp
from scipy.integrate import simpson,trapezoid
from scipy.optimize import brentq
D=Path(__file__).resolve().parents[2] / "data/three_depths"
b=1/(330*8.617333262145e-5)
eta=np.array([0,.25,.5,.75,.8125,.875,.9375,.96875,.984375,1.])
E=eta[-5:]
off=json.loads((D/'offset.json').read_text())['offset_eV']
forecast=pd.read_csv(D/'mid4_forecast.csv',index_col=0)
F=forecast.forecast.values[-5:]
base=forecast.direct_linear.values[-5:]
Delta=forecast.loc['contrast_eV','forecast']
K=[f'p{x:g}' for x in E]
def mbar(x,h):
    z,j,N=np.unique(h,return_inverse=True,return_counts=True)
    mu=np.bincount(j,weights=x)/N
    f=np.r_[0,np.cumsum(b*np.diff(z)*(mu[:-1]+mu[1:])/2)]
    L=np.log(N)-np.outer(x*b,z)
    for it in range(100):
        A=L+f
        a=A.max(axis=1)
        p=np.exp(A-a[:,None]); den=p.sum(1);p/=den[:,None]
        r=p.sum(0)-N
        if max(abs(r)/N)<1e-10:break
        H=np.diag(p.sum(0))-p.T@p
        move=np.linalg.solve(H[1:,1:],r[1:])
        f[1:]-=move/max(1,max(abs(move))/3)
    else:raise ValueError('MBAR did not converge')
    return z,N,f,p/N,a+np.log(den)
def weights(v,x,den):
    y=-np.outer(v,x*b)-den
    a=np.exp(y-y.max(axis=1,keepdims=True))
    return a/a.sum(axis=1,keepdims=True)
def thermo(g,save=False):
    x=g.eps.values+off
    z,n,f,w,den=mbar(x,g.eta)
    m=w.T@x
    var=w.T@(x*x)-m*m
    k3=w.T@(x**3)-3*m*var-m**3
    df=f[-1]/b; R=df-m[-1]; L=m[0]-df
    result=dict(dF=df,mu0=m[0],mu1=m[-1],R=R,F=L,S=R+L,D=(R-L)/(R+L),twoPoint=(m[0]+m[-1])/2)
    if save:
        overlap=w.T@w*n
        pd.DataFrame(overlap,index=z,columns=z).to_csv(D/'overlap.csv')
        tab=pd.DataFrame(dict(eta=z,n=n,mean=m,V=var,k3=k3,skew=k3/var**1.5,ess=1/(w*w).sum(0),A=f/b))
        tab.to_csv(D/'thermo.csv',index=False);print(tab.to_string(index=False))
        print('adjacent overlaps',np.diag(overlap,1))
        v=np.linspace(0,1,1025)
        wt=weights(v,x,den)
        u=wt@x; V=wt@(x*x)-u*u
        sig=wt@(x**3)-3*u*V-u**3
        pd.DataFrame(dict(eta=v,mean=u,V=V,k3=sig)).to_csv(D/'path.csv',index=False)
        print('checks',simpson(u,x=v)-df,simpson(v*V*b,x=v)-R,simpson((1-v)*V*b,x=v)-L)
    return dict(result,**{f'V{z[i]:g}':var[i] for i in range(len(z))},**{f'k{z[i]:g}':k3[i] for i in range(len(z))})
def resampler(g,ps,seed):
    # HREX linked within chronological blocks. Each fixed state gets a separate draw.
    rng=np.random.default_rng(seed)
    groups=[]
    for a,q in g.groupby('a'):
        unit=[]
        for key,j in q.groupby(q.r.clip(upper=0)):
            steps=np.sort(j.step.unique())
            length=int(round(ps*2000/np.diff(steps).min()))
            ind=np.stack([v.index.values for _,v in j.groupby('step')])
            unit.append((ind,length))
        groups.append(unit)
    def draw():
        take=[]
        for i in rng.integers(0,len(groups),size=len(groups)):
            for ind,L in groups[i]:
                n=len(ind); k=rng.integers(0,n,size=(n+L-1)//L)
                ids=(k[:,None]+np.arange(L))%n
                take.append(ind[ids.ravel()[:n]].ravel())
        return g.loc[np.concatenate(take)]
    return draw
def summarize(tab,point):
    def percentile(q):
        # Zero measured populations can imply an infinite free-energy difference.
        return pd.Series({k:x.quantile(q,interpolation="nearest" if np.isinf(x).any() else "linear") for k,x in tab.items()})
    summary=pd.DataFrame(dict(point=point,lo=percentile(.025),hi=percentile(.975)))
    for key in ('eta_half','eta_zero'):
        if key in tab and tab[key].notna().mean()<.975:
            summary.loc[key,['lo','hi']]=np.nan  # no interval from rare crossings
    return summary
def boot(name,g,fn,ps=5,count=400,seed=4240):
    sample=resampler(g.reset_index(drop=True),ps,seed)
    tab=pd.DataFrame([fn(sample()) for _ in range(count)])
    tab.to_csv(D/(name+'_boot.csv'),index=False)
    summary=summarize(tab,fn(g))
    summary.to_csv(D/(name+'_stats.csv'))
    print(name,summary.to_string(),flush=True)
    return tab
def reduced(p1,delta=Delta,grid=E):
    aa=grid[0]; t=logit(p1)
    p=expit(t-b*delta*(1-grid))
    J=(np.logaddexp(0,t)-np.logaddexp(0,t-b*delta*(1-aa)))/b
    return p,delta*(p1-aa*p[0])-J,J-delta*(1-aa)*p[0]
def pop(g,cut=6,save=None,nv=129):
    x=g.eps.values
    z,n,f,w,den=mbar(x,g.eta)
    v=np.linspace(max(.875,z.min()),1,nv)
    W=weights(v,x,den)
    h=(g.d.values>cut).astype(float)
    mean,p,mS,mC=(W@np.array([x,h,x*h,x*(1-h)]).T).T
    c=mC/np.maximum(1-p,1.e-14)-mS/np.maximum(p,1.e-14)
    mix=p*(1-p)*c*c
    R=simpson(v*b*mix,x=v); L=simpson((1-v)*b*mix,x=v)
    V=W@(x*x)-mean*mean
    k=W@(x**3)-3*mean*V-mean**3
    def root(y):
        cross=np.flatnonzero(y[:-1]*y[1:]<=0)
        if len(cross)==0:return np.nan
        i=cross[0];return v[i]-y[i]*(v[i+1]-v[i])/(y[i+1]-y[i])
    select=np.rint((E[E>=v[0]]-v[0])/(1-v[0])*(nv-1)).astype(int)
    q=p[select]
    if save:
        pd.DataFrame(dict(eta=v,p=p,contrast=c,Vmix=mix,V=V,k3=k,mean=mean+off,ess=1/(W*W).sum(1),d=W@g.d.values,rg=W@g.rg.values)).to_csv(D/(save+'_profile.csv'),index=False)
        print(save,'work closure',R-trapezoid(v*c,x=p),'slope closure',max(abs(np.gradient(p,v)[1:-1]-(b*p*(1-p)*c)[1:-1])))
    ans=dict(zip(K[-len(q):],q))
    if len(q)==5:
        ans.update(mse=np.mean((q-F)**2),linear=np.mean((q-base)**2),gain=np.mean((q-F)**2-(q-base)**2))
    ans.update(dp=p[-1]-p[0],G1=-logit(p[-1]),eta_half=root(p-.5),eta_zero=root(k),peak=v[np.argmax(V)],contrast=(R+L)/(p[-1]-p[0]) if p[-1]!=p[0] else np.nan,Rmix=R,Fmix=L,Rwin=simpson(v*b*V,x=v),Fwin=simpson((1-v)*b*V,x=v),d1=W[-1]@g.d.values,rg1=W[-1]@g.rg.values)
    return ans
if __name__=='__main__' and sys.argv[1]=='full':
    raw=pd.read_csv(D/'raw.csv.gz')
    g=raw[(raw.step>=100000)&(raw.step%200==0)]
    print(thermo(g,True))
    tests={'all':g,'first':g[g.step<165000],'second':g[g.step>=165000],'cut60':g[g.step>=120000],'cut70':g[g.step>=140000],'half_stride':raw[raw.step>=100000]}
    tests.update({f'group{a}':t for a,t in g.groupby('a')})
    tab=pd.DataFrame({i:thermo(t) for i,t in tests.items()}).T
    tab.to_csv(D/'thermo_sensitivity.csv');print(tab.iloc[:,:8])
    boot('thermo',g,thermo)
    boot('thermo10',g,thermo,10,200,12391)

def condition(g,axis=E):
    # Direct fractions from the endpoint alone. Training groups and test group are disjoint.
    records=[]
    for a,t in g.groupby('a'):
        train=g[(g.a!=a)&(g.eta==1)]
        p1=(train.d>6).mean()
        obs=pop(t)
        q=np.array([obs[k] for k in K[-len(axis):]])
        p,r,f=reduced(p1,grid=axis)
        result=dict(a=a,p1_train=p1,p1_test=q[-1],predR=r,obsR=obs['Rmix'],predF=f,obsF=obs['Fmix'],
                    mse_nonendpoint=np.mean((p[:-1]-q[:-1])**2),
                    **{'pred_'+k:x for k,x in zip(K[-len(axis):],p)},
                    **{'obs_'+k:x for k,x in zip(K[-len(axis):],q)})
        records.append(result)
    return pd.DataFrame(records)

def score(g,tab,point):
    q=np.array([point[k] for k in K])
    ss=tab[K].values
    mx=np.max(np.abs(ss-q),axis=1)
    print('simultaneous absolute half-width',np.quantile(mx,.95),'max residual',np.max(abs(q-F)),np.max(abs(q-base)))
    B,I=[pd.read_csv(D/f'../sumrule/boot_{d}.csv').sort_values('rep') for d in 'BI']
    w=(7.788850-4)/(7.788850-.840970)
    o=(1-w)*logit(B.p_end)+w*logit(I.p_end)
    u=(1-w)*B.deps_per_dp+w*I.deps_per_dp
    tr=expit(o.values[:,None]-b*u.values[:,None]*(1-E))
    names=[f'p_{x:.6f}' for x in E]
    direct=((1-w)*B[names]+w*I[names]).values
    # Independent outer product of bootstrap draws. Keep paired B and I uncertainty.
    diff=((tr[:,None,:]-ss)**2-(direct[:,None,:]-ss)**2).mean(-1).ravel()
    print('joint MSE difference',np.quantile(diff,[.025,.5,.975]))
    for label,vec in [('mechanistic',tr),('linear',direct)]:
        gap=vec[:,None,:]-ss
        print(label,'joint errors at states',np.quantile(gap.reshape(-1,5),[.025,.975],axis=0))
    cv=condition(g)
    cv.to_csv(D/'crossval.csv',index=False)
    print('independent groups',cv.to_string(index=False))
    print('averages',cv.mean().to_dict())
    print('cv RMSE, MAE R',np.sqrt(cv.mse_nonendpoint.mean()),abs(cv.predR-cv.obsR).mean())
    p1=(g.loc[g.eta==1,'d']>6).mean()
    p,r,f=reduced(p1)
    print('pooled direct endpoint',p1,p,r,f)
    pred=cv[['pred_'+k for k in K]].mean().values
    test=cv[['obs_'+k for k in K]].mean().values
    pd.DataFrame(dict(eta=E,forecast=F,linear=base,observed=q,lower=tab[K].quantile(.025).values,
                      upper=tab[K].quantile(.975).values,conditional_direct=p,fold_mean=pred,fold_observed=test)).to_csv(D/'prediction.csv',index=False)
    print('cross-model test with fixed p1 in each fold')
    for dd in [1.089511297,1.30105811]:
        print(dd,np.mean([reduced(p1,delta=dd)[1] for p1 in cv.p1_train]))
    return cv
if __name__=='__main__' and sys.argv[1]=='pop':
    t=pd.read_csv(D/'paired.csv.gz')
    checks=[]
    for i,z in enumerate('MBI'):
        g=t[t.region==z].copy()
        main=pop(g,save=z,nv=1025)
        print(z,main)
        print('contrast & contribution vs cutoff')
        pieces={'all':g,'first':g[g.step<(165000 if z=='M' else 130000)],'second':g[g.step>=(165000 if z=='M' else 130000)],'cut60':g[g.step>=120000]}
        pieces.update({f'group{k}':v for k,v in g.groupby('a')})
        for k,v in pieces.items():
            checks.append(dict(region=z,selection=k,**pop(v)))
        for cut in [5.5,6.5]:
            checks.append(dict(region=z,selection=f'd{cut}',**pop(g,cut=cut)))
        if z=='M':
            draws=boot('pop',g,pop,count=600)
            print('crossing draws',draws.eta_half.notna().sum())
            score(g,draws,main)
            boot('pop10',g,pop,10,300,882)
        shared=g[g.eta>=.9375].copy()
        cond=condition(shared,E[1:])
        print('common window',z,cond.mean().to_dict())
        cond.to_csv(D/(z+'_shared_cv.csv'),index=False)
        boot(z+'_shared',shared,pop,5,300,583+i)
    pd.DataFrame(checks).to_csv(D/'pop_sensitivity.csv',index=False)
    print(pd.DataFrame(checks)[['region','selection','p1','Rmix','Fmix','contrast','eta_half']])
