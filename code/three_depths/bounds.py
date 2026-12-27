"""Cauchy-Schwarz lower bounds on exchange work in the original 0.875 to 1 window."""
from analyse import E,D,b,np,pd,K,json
def limits(p):
    assert np.isfinite(p).all()
    theta=np.arcsin(np.sqrt(np.clip(p,0,1)))
    delta=4*np.diff(theta,axis=1)**2/b
    return dict(R_two=4*(theta[:,-1]-theta[:,0])**2/b/(-np.log(E[0])),
                R_five=np.sum(delta/np.diff(np.log(E)),axis=1),
                F_five=np.sum(delta[:,:-1]/(-np.diff(np.log(1-E[:-1]))),axis=1))
records=[]
point=json.loads((D/'../sumrule/point.json').read_text())
for z in 'BMI':
    if z=='M':
        v=pd.read_csv(D/'pop_boot.csv');g=pd.read_csv(D/'pop_stats.csv',index_col=0).point
        p=np.r_[g[K].values[None,:],v[K]]
        R=np.r_[g.Rmix,v.Rmix]; F=np.r_[g.Fmix,v.Fmix]
    else:
        v=pd.read_csv(D/('../sumrule/boot_'+z+'.csv'))
        g=pd.read_csv(D/'../sumrule/states_window.csv').query('depth==@z').sort_values('eta')
        p=np.r_[g.p.values[None,:],v[[f'p_{x:.6f}' for x in E]].values]
        R=np.r_[point[z]['lam_R_mix'],v.lam_R_mix]
        F=np.r_[point[z]['lam_F_mix'],v.lam_F_mix]
    out=limits(p)
    for key,t in out.items():
        work=R if key[0]=='R' else F
        assert np.all(t<=work+2e-6)
        lo,hi=np.quantile(t[1:],[.025,.975])
        records.append(dict(region=z,bound=key,estimate=t[0],lo=lo,hi=hi,work=work[0],fraction=t[0]/work[0]))
df=pd.DataFrame(records)
df.to_csv(D/'bounds.csv',index=False)
print(df)
