"""Product-state radial PMFs and basin averages for the ACIE SI.

Use the Figure S16 separation pool and ten-state fit. The uniform slab is
centred on the oxygen COM. The reference origin is the restraint anchor.
"""
from pathlib import Path
from math import pi, sqrt, acos, log
import numpy as np
import pandas as pd
from scipy.integrate import quad

import variance_decomposition as vd

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "outputs/population"
HERE.mkdir(parents=True, exist_ok=True)
PMF = ROOT / "data/population"
A = 15.577699787 / 2
KT = 8.617333262145e-5 * 330
Z = {"B": 0., "I": 0.840970 - 7.788850}  # relative to oxygen COM, angstrom


def volume_fraction(r, z0, span):
    """Integrate a sphere intersected with the lateral minimum-image square."""
    def area(z):
        s2 = max(0., r*r - z*z)
        if s2 <= A*A:
            return pi*s2
        if s2 >= 2*A*A:
            return 4*A*A
        return pi*s2 - 4*(s2*acos(A/sqrt(s2)) - A*sqrt(s2-A*A))

    if r <= 0:
        return 0.
    lo, hi = max(-r, -span/2-z0), min(r, span/2-z0)
    cuts = [sign * sqrt(r*r-u) for u in (0, A*A, 2*A*A) if r*r > u for sign in (-1,1)]
    v = quad(area, lo, hi, points=[c for c in cuts if lo<c<hi], epsabs=1e-8, epsrel=1e-10)[0]
    f = v/(4*A*A*span)
    if r <= A:
        cap = lambda h: pi*h*h*(r-h/3)
        exact = (4*pi*r**3/3 - cap(r+lo) - cap(r-hi))/(4*A*A*span)
        np.testing.assert_allclose(f, exact, atol=1e-12)
    return min(1., f)


def main():
    profiles, basins = [], []
    for dep, z0 in Z.items():
        df = vd.load(dep, cut_ps=50., restrict_to_d=True)
        fit = vd.fit(df)
        assert len(fit["states"]) == 10 and fit["states"][-1] == 1
        assert not df.duplicated(["xyz_path", "step"]).any()
        w = fit["weights"][:, -1]
        np.testing.assert_allclose(w.sum(), 1., atol=1e-8, rtol=0)
        w = w / w.sum()
        d = df.d.to_numpy()
        edges = np.arange(0., 21., 0.5)
        p = np.histogram(d, edges, weights=w)[0]
        q = np.diff([volume_fraction(r, z0, 16.3) for r in edges])
        q[np.abs(q)<1e-13] = 0.
        assert np.all(q>=0) and np.all(q[p>0]>0)
        np.testing.assert_allclose([p.sum(), q.sum()], 1., atol=1e-10)
        with np.errstate(divide="ignore", invalid="ignore"):
            rev = np.where(p>0, -KT*np.log(p/q), np.nan)
        profiles.append(pd.DataFrame(dict(depth=dep, left_A=edges[:-1], right_A=edges[1:],
            P_data=p, P_slab=q, W_relative_eV=rev-np.nanmin(rev))))
        frozen = pd.read_csv(PMF / f"pmf_twostate_{dep}.csv").query("alpha == 1").iloc[0]
        boot = pd.read_csv(PMF / f"pmf_twostate_boot_{dep}.csv").query("alpha == 1")
        for span in (16.3, 15.5777, 17.):
            for cut in (5.5, 6., 6.5):
                ps = w[d>cut].sum()
                vc = volume_fraction(cut, z0, span)
                geom = log((1-vc)/vc)
                g = log((1-ps)/ps)
                low, high = np.nan, np.nan
                if cut == 6.:
                    np.testing.assert_allclose([ps, KT*g], [frozen.p6, frozen.dG6], atol=1e-9)
                    low, high = np.percentile(boot.dG6/KT+geom, [2.5, 97.5])
                basins.append(dict(depth=dep, n_frames=len(df), span_A=span, cutoff_A=cut,
                    p_sep=ps, volume_compact=vc, volume_separated=1-vc, G1_kBT=g,
                    log_volume_ratio=geom, delta_W_kBT=g+geom, delta_W_eV=KT*(g+geom),
                    boot_lo_kBT=low, boot_hi_kBT=high, n_boot=len(boot) if cut==6 else 0))
    pd.concat(profiles).to_csv(HERE / "jacobian_profile.csv", index=False)
    result = pd.DataFrame(basins)
    result.to_csv(HERE / "jacobian_basins.csv", index=False)
    print(result.query("cutoff_A == 6").to_string(index=False))


if __name__ == "__main__":
    main()
