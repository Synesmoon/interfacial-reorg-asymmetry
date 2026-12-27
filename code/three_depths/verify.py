"""Verify calibration, joins, reference controls and reported estimates from the supplied data."""
from analyse import D,np,pd,mbar,b,off,pop,thermo
from population_test import stats as heldout
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--write', action='store_true', help='replace control and cutoff tables')
args = parser.parse_args()


def check_table(table, name):
    path = D / name
    if args.write:
        table.to_csv(path, index=False)
    stored = pd.read_csv(path)
    pd.testing.assert_frame_equal(table.reset_index(drop=True), stored,
                                  check_dtype=False, atol=1e-9, rtol=1e-9)

from scipy.integrate import simpson
cal=pd.read_csv(D/'calibration.tsv',sep='\t')
cal=cal[(cal.source=='stage3b_calibration')&(cal.alpha>0)]
assert len(cal)==36
np.testing.assert_allclose((cal.dft_gap_eV-cal.mace_gap_current_eV).mean(),off,atol=1.e-10)
models=pd.read_csv(D/'model_comparison.csv')
assert len(models)==462 and models.v5_minus_stored.abs().max()<5.1e-5
raw=pd.read_csv(D/'raw.csv.gz')
assert len(raw)==69030 and not raw.duplicated(['a','step','r']).any()
g=raw[(raw.step>=100000)&(raw.step%200==0)]
assert len(g)==19530 and g.groupby('eta').size().eq(1953).all()
t=thermo(g)
np.testing.assert_allclose([t['dF'],t['F'],t['R']],[4.6401457021,1.7302222629,3.4598026205],atol=1.e-8)
v=pd.read_csv(D/'path.csv')
np.testing.assert_allclose(simpson(b*v.V*v.eta,x=v.eta),t['R'],atol=1.e-8)
paired=pd.read_csv(D/'paired.csv.gz')
assert len(paired)==4215 and not paired.duplicated(['region','a','step','r']).any()
control=[];sens=[]
for z in 'BMI':
    source=raw if z=='M' else pd.read_csv(D/f'{z}_control_gaps.csv.gz')
    q=paired[paired.region==z]
    keys=['a','step','r']
    joined=q.merge(source,on=keys,validate='one_to_one')
    assert len(joined)==len(q)
    np.testing.assert_allclose(joined.eps_x,joined.eps_y,atol=1.e-8)
    np.testing.assert_equal(joined.eta_x.values,joined.eta_y.values)
    if z!='M':
        for group,y in [('all',source),*list(source.groupby('a'))]:
            x=y.eps.values
            eta,n,f,w,den=mbar(x,y.eta)
            m=w.T@x; V=w.T@(x*x)-m*m; k=w.T@(x**3)-3*m*V-m**3
            control.append(pd.DataFrame(dict(region=z,group=group,eta=eta,n=n,V=V,k3=k,eff=1/(w*w).sum(0))))
    else:
        y=pop(q,nv=1025)
        np.testing.assert_allclose([y['p1'],y['Rmix'],y['Fmix']],[.31920236,.43349211,.010440774],atol=1.e-7)
        assert np.isnan(y['eta_half'])
    for cut in (5.5,6.,6.5):
        q4=q[q.eta>=.9375]
        h=heldout(q4.assign(d=q4.d+(6-cut)))
        sens.append(dict(region=z,cut=cut,**h))
a=pd.concat(control)
a['group'] = a['group'].astype(str)
check_table(a, 'control_moments.csv')
for g in ['all','0','1','2']:
    u=a[(a.region=='I')&(a.group.astype(str)==g)]
    assert u.k3.iloc[0]<0 and u.k3.iloc[1]>0
s=pd.DataFrame(sens)
check_table(s, 'holdout_cutoff.csv')
print('Reverse exchange MAE by cutoff (eV)',s.errorR.abs().groupby(s.cut).mean())
for k,e in [('R',.03048956),('F',.00071543)]:
    np.testing.assert_allclose(s.loc[s.cut==6,'error'+k].abs().mean(),e,atol=1.e-7)
data=pd.read_csv(D/'singlet_pairs.csv')
valid=data.loc[data.included.astype(bool)]
assert len(valid)==14
print('S12 slope, intercept',np.polyfit(valid.eps_dft,valid.S1,1))
print('Verified total works, density joins, independent moments and population tests.')
