"""Check reference MBAR estimates, output cadence and descriptor matching.

Write the diagnostic estimates to outputs/reference_checks. The archived
figure and table inputs are never modified. Use --boot 200 for intervals on
the fourth cumulant with the same block draws as the population analysis.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import root
from scipy.special import logsumexp
import variance_decomposition as vd
from crossover_sumrule import resample

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/reference_checks'
STATES = np.array([0, .25, .5, .75, .8125, .875, .9375, .96875, .984375, 1.])


def stats(df, initial):
    """Solve the nine independent MBAR equations and evaluate central moments."""
    e = df.eps.to_numpy()
    n = df.groupby('alpha_grid').size().reindex(STATES, fill_value=0).to_numpy()
    if n.min() == 0:
        raise ValueError('Missing Hamiltonian')
    u = vd.BETA * (e[:, None] - e.mean()) * STATES
    logn = np.log(n)

    def weights(y):
        x = np.r_[0., y] - u
        return np.exp(x - logsumexp(x + logn, axis=1)[:, None])

    def equations(y):
        w = weights(y)
        s = w.sum(axis=0)
        jac = np.diag(s) - (w.T @ w) * n
        return s[1:] - 1, jac[1:, 1:]

    guess = initial - vd.BETA * e.mean() * STATES
    result = root(equations, guess[1:], jac=True, tol=1e-10)
    w = weights(result.x)
    np.testing.assert_allclose(w.sum(axis=0), 1, rtol=0, atol=1e-8)
    w /= w.sum(axis=0)
    f = np.r_[0., result.x] + vd.BETA * e.mean() * STATES
    mu = e @ w
    c = e[:, None] - mu
    v = (w*c**2).sum(axis=0)
    table = pd.DataFrame(dict(eta=STATES, n=n, f=f, mean=mu, var=v,
                             kappa3=(w*c**3).sum(axis=0),
                             kappa4=(w*c**4).sum(axis=0)-3*v**2))
    return table, w


def main(boot):
    OUT.mkdir(exist_ok=True, parents=True)
    trajectory = ROOT / 'data/trajectory'
    frames = pd.read_csv(trajectory/'frames.csv.gz')
    cuts = pd.read_csv(trajectory/'stationarity_by_run.csv').set_index('run_id').cut_ps
    frames['ps'] = frames.step/2000
    frames['alpha_grid'] = frames.alpha.round(6)
    frames['cut'] = frames.run_id.map(cuts)
    assert frames.cut.notna().all() and not frames.duplicated(['xyz_path','step']).any()
    ref = pd.read_csv(ROOT/'data/thermodynamics/thermo_full.csv')
    point, draws, summary, matches = [], [], [], []
    for k, dep in enumerate('BI'):
        df = frames[frames.depth == dep]
        archive = df[df.ps >= df.cut]
        desc = vd.load(dep)
        target = ref[ref.depth == dep]
        for name, group in [('reference', archive),
                            ('same_cuts_0.05ps', archive[archive.step % 100 == 0]),
                            ('50ps_cut_0.1ps', df[(df.ps >= 50) & (df.step % 200 == 0)]),
                            ('descriptor_pool', desc)]:
            tab, w = stats(group, target.f.to_numpy())
            if name == 'reference':
                for col in ['n', 'mean', 'var', 'kappa3', 'f']:
                    np.testing.assert_allclose(tab[col], target[col], atol=2e-7, rtol=0)
            free = tab.f.iloc[-1]/vd.BETA
            summary.append(dict(depth=dep, sample=name, n=len(group), deltaF=free,
                                lambda_F=tab['mean'].iloc[0]-free,
                                lambda_R=free-tab['mean'].iloc[-1]))
            point.append(tab.assign(depth=dep, sample=name))
        # The legacy join uses the same run_id for the three fixed states.
        # Bound the probability affected by any fixed-state assignment.
        for i in range(5, 10):
            fixed = desc.kind.eq('fixed').to_numpy()
            matches.append(dict(depth=dep, eta=STATES[i],
                                fixed_weight=w[fixed, i].sum(),
                                p_separated=w[desc.d.to_numpy()>6, i].sum()))
        rng = np.random.default_rng(20261105 + k)
        saved = pd.read_csv(ROOT/f'data/sumrule/boot_{dep}.csv').set_index('rep')
        for rep in range(boot):
            sample = resample(desc, rng)
            estimate, _ = stats(sample, tab.f.to_numpy())
            if rep in saved.index:
                for i in range(5, 10):
                    expected = saved.loc[rep, f'k3_{STATES[i]:.6f}']
                    np.testing.assert_allclose(estimate.kappa3.iloc[i], expected, atol=1e-7)
            draws.append(estimate[['eta','kappa4']].assign(depth=dep, rep=rep))
    pd.concat(point).to_csv(OUT/'moments.csv', index=False)
    pd.DataFrame(matches).to_csv(OUT/'fixed_weights.csv', index=False)
    works = pd.DataFrame(summary)
    print(works.to_string(index=False))
    works.to_csv(OUT/'works.csv', index=False)
    if boot:
        b = pd.concat(draws)
        b.to_csv(OUT/'kappa4_boot.csv', index=False)
        q = b.groupby(['depth','eta']).kappa4.quantile([.025,.975]).unstack()
        d = pd.concat(point).query("sample == 'descriptor_pool'").set_index(['depth','eta'])
        out = d[['n','kappa4']].join(q)
        out.to_csv(OUT/'kappa4.csv')
        print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--boot', type=int, default=0)
    main(parser.parse_args().boot)
