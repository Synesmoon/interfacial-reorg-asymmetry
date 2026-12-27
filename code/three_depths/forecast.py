"""Reproduce the pre-analysis prediction from archived B/I data alone. No mid-depth data are read."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "data/three_depths"
SR = ROOT.parent / "sumrule"
BETA = 1/(8.617333262145e-5*330)
W = (7.788850-4)/(7.788850-.840970)
ETA = np.array([.875, .9375, .96875, .984375, 1.0])


def mix(b, i):
    return (1-W)*b + W*i


def forecast(b, i):
    # Hypothesis: endpoint log odds and effective contrast are linear in anchor depth.
    def logodds(row):
        p = row['p_end']
        return np.log(p/(1-p))
    z = mix(logodds(b), logodds(i))
    delta = mix(b['deps_per_dp'], i['deps_per_dp'])
    a = ETA[0]
    u = z - BETA*delta*(1-a)
    pa, p1 = 1/(1+np.exp(-u)), 1/(1+np.exp(-z))
    integral = (np.logaddexp(0,z) - np.logaddexp(0,u))/BETA
    ans = {'G1/kBT':-z, 'contrast_eV':delta,
           'eta_star_extrapolated_if_outside':1-z/(BETA*delta),
           'lambda_R_mix_window_eV':delta*(p1-a*pa)-integral,
           'lambda_F_mix_window_eV':integral-delta*(1-a)*pa}
    for eta in ETA:
        ans[f'p_{eta:.6f}'] = 1/(1+np.exp(BETA*delta*(1-eta)-z))
    return ans


def prediction():
    point = json.loads((SR/'point.json').read_text())
    train = [pd.read_csv(SR/f'boot_{d}.csv').set_index('rep').sort_index() for d in 'BI']
    assert train[0].index.equals(train[1].index) and len(train[0])==200
    print('I weight', W, 'beta', BETA)
    central = forecast(point['B'],point['I'])
    resampled = pd.DataFrame(forecast(*train))
    assert np.isfinite(resampled.values).all()
    states = pd.read_csv(SR/'states_window.csv').pivot(index='eta',columns='depth',values='p')
    base = {f'p_{eta:.6f}':mix(states.loc[eta,'B'],states.loc[eta,'I']) for eta in ETA}
    for direction in "RF":
        key = f'lam_{direction}_mix'
        base[f'lambda_{direction}_mix_window_eV'] = mix(point['B'][key],point['I'][key])
    result = pd.DataFrame({'forecast':central, 'BI_q025':resampled.quantile(.025),
                           'BI_q975':resampled.quantile(.975), 'direct_linear':pd.Series(base)})
    print(result.to_string())
    roots = resampled['eta_star_extrapolated_if_outside']
    print('draws with crossover inside the window', roots.between(ETA[0],1).sum())
    for d in 'BI':
        f = forecast(point[d],point[d])
        print(d, 'model vs archive (in sample)', [(eta, f[f'p_{eta:.6f}'],states.loc[eta,d]) for eta in ETA])
        print('lambda_R_mix_window', f['lambda_R_mix_window_eV'], point[d]['lam_R_mix'])
    print('draws with nonpositive contrast', (resampled.contrast_eV<=0).sum())
    result.to_csv(ROOT/'mid4_forecast.csv', index_label='quantity',float_format='%.9g')


if __name__ == '__main__':
    prediction()
