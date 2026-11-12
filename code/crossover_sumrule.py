#!/usr/bin/env python3
"""Population-transfer sum rule for the directed reorganization works.

Date: 2026-11-05. Additive, read-only analysis of frozen tables.
No MD, no DFT, no scheduler submission.

Exact relations (H_eta = H_R + eta*eps, T = 330 K, eps = H_T - H_R in eV)
-------------------------------------------------------------------------
For a class indicator 1_S, d<1_S>/deta = -beta Cov_eta(1_S, eps). With the
compact class C (d <= 6 A), the separated class S (d > 6 A), p = <1_S> and
Delta_eps = m_S - m_C, Cov(1_S, eps) = p(1-p) Delta_eps. Hence

    dp/deta = -beta p(1-p) Delta_eps                      (path relation)
    beta V_mix deta = -Delta_eps dp,  V_mix = p(1-p) Delta_eps^2

so the mixing part of the works is a population-transfer integral:

    S_mix     = beta int V_mix deta      = -int Delta_eps dp
    lam_R^mix = beta int eta V_mix deta  = -int eta Delta_eps dp
    D_mix     = 2 eta_p - 1,  eta_p = lam_R^mix / S_mix.

The same covariance is the gain to a basin-selective bias b,
d<eps>/db = -beta p(1-p) Delta_eps. Both hold exactly for the MBAR-reweighted
estimator; the dense-grid comparison is a quadrature check.

Part A: production full-path profile (20261030 dense_path_full.csv), centroid
of the interfacial variance increase and the chord area of mu(eta).
Part B: the d-bearing pool and loader of 20261029_kl_decomposition_tabs_v1,
identical to 20261103_twostate_mechanism_check_v1, on a dense eta grid over
0.875 <= eta <= 1, where both classes are populated on the product side.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RUNS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RUNS / "20261029_kl_decomposition_tabs_v1/scripts"))
import variance_decomposition as vd  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "outputs"
DENSE = RUNS / "20261030_thermo_boot_v1/outputs/dense_path_full.csv"
NOV3 = RUNS / "20261103_twostate_mechanism_check_v1/outputs/mixing_work_product_window.csv"
PMF = RUNS / "20261031_pmf_d_v1/outputs"
BETA = vd.BETA
CUT = 6.0
WIN = (0.875, 1.0)
REPORT_STATES = (0.875, 0.9375, 0.96875, 0.984375, 1.0)
K_LADDER = (4, 6, 8, 12, 16, 24)
trap = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------- part A
def centroid_part():
    t = pd.read_csv(DENSE)
    prof, rows = {}, {}
    for dep in ("B", "I"):
        g = t[t.depth == dep].sort_values("alpha")
        a = g.alpha.to_numpy(float)
        V = g["var"].to_numpy(float)
        mu = g["mean"].to_numpy(float)
        f = g.f.to_numpy(float)
        dF = float(f[-1] - f[0]) / BETA
        S = float(BETA * trap(V, a))
        lR = float(BETA * trap(a * V, a))
        rows[dep] = dict(dF=dF, dF_int_mu=float(trap(mu, a)), mu0=float(mu[0]),
                         mu1=float(mu[-1]), S=S, lam_R=lR, lam_F=S - lR,
                         two_point=float(0.5 * (mu[0] + mu[-1])),
                         chord_area=float(dF - 0.5 * (mu[0] + mu[-1])),
                         D=float((2 * lR - S) / S))
        prof[dep] = (a, V)
    a = prof["B"][0]
    assert np.allclose(a, prof["I"][0])
    dV = prof["I"][1] - prof["B"][1]
    dS = float(BETA * trap(dV, a))
    dlR = float(BETA * trap(a * dV, a))
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (dV[1:] + dV[:-1]) * np.diff(a))]) * BETA
    win = a >= WIN[0] - 1e-12
    d = {k: rows["I"][k] - rows["B"][k] for k in rows["B"]}
    eb = dlR / dS
    res = dict(B=rows["B"], I=rows["I"], delta=d, dS_path=dS, dlam_R_path=dlR,
               eta_bar_delta=eb, window=list(WIN),
               dlam_R_window=float(BETA * trap((a * dV)[win], a[win])),
               dS_window=float(BETA * trap(dV[win], a[win])),
               closure_dlamF=float(d["lam_F"] - (1 - eb) * dS),
               closure_dF=float(d["dF"] - (d["mu0"] - (1 - eb) * dS)),
               closure_chord=float(d["chord_area"] - 0.5 * (rows["I"]["S"] * rows["I"]["D"]
                                                            - rows["B"]["S"] * rows["B"]["D"])))
    for fr in (0.1, 0.25, 0.5, 0.75, 0.9):
        res[f"eta_at_{int(round(100 * fr))}pct_of_dS"] = float(np.interp(fr * dS, cum, a))
    return res


# ---------------------------------------------------------------- part B
def weights_on_grid(df, fit, eta):
    x = df.eps.to_numpy(float)
    den = np.logaddexp.reduce(np.log(fit["counts"])[None, :] + fit["f"][None, :]
                              - BETA * x[:, None] * fit["states"][None, :], axis=1)
    logw = -BETA * eta[:, None] * x[None, :] - den[None, :]
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    return w / w.sum(axis=1, keepdims=True)


def class_moments(w, x, mask):
    W = w[:, mask].sum(axis=1)
    m = (w[:, mask] @ x[mask]) / W
    c = x[mask][None, :] - m[:, None]
    return W, m, (w[:, mask] * c**2).sum(axis=1) / W, (w[:, mask] * c**3).sum(axis=1) / W


def profile(df, fit, eta):
    x = df.eps.to_numpy(float)
    sep = df.d.to_numpy(float) > CUT
    w = weights_on_grid(df, fit, eta)
    p, mS, vS, kS = class_moments(w, x, sep)
    q, mC, vC, kC = class_moments(w, x, ~sep)
    mu = w @ x
    c = x[None, :] - mu[:, None]
    V = (w * c**2).sum(axis=1)
    k3 = (w * c**3).sum(axis=1)
    de = mS - mC
    tab = pd.DataFrame(dict(
        eta=eta, p=p, m_C=mC, m_S=mS, v_C=vC, v_S=vS, deps=de, mu=mu, V=V,
        V_mix=p * (1 - p) * de**2, V_within=q * vC + p * vS, kappa3=k3,
        k3_within=q * kC + p * kS, k3_cross=3 * p * (1 - p) * de * (vS - vC),
        k3_mix=p * (1 - p) * (1 - 2 * p) * de**3, ess=1.0 / (w**2).sum(axis=1)))
    assert np.max(np.abs(tab.V - tab.V_mix - tab.V_within)) < 1e-9
    assert np.max(np.abs(tab.kappa3 - tab.k3_within - tab.k3_cross - tab.k3_mix)) < 1e-9
    return tab, w


def summarize(tab):
    e, p, de = tab.eta.to_numpy(), tab.p.to_numpy(), tab.deps.to_numpy()
    V, Vm = tab.V.to_numpy(), tab.V_mix.to_numpy()
    S_tot, lR_tot = BETA * trap(V, e), BETA * trap(e * V, e)
    S_mix, lR_mix = BETA * trap(Vm, e), BETA * trap(e * Vm, e)
    dp = np.diff(p)
    dem, em = 0.5 * (de[1:] + de[:-1]), 0.5 * (e[1:] + e[:-1])
    pr = -BETA * p * (1 - p) * de
    g = np.gradient(p, e)
    s = np.flatnonzero(np.diff(np.sign(p - 0.5)) != 0)
    eta_star = np.nan
    if len(s):
        i = s[0]
        eta_star = float(e[i] + (0.5 - p[i]) * (e[i + 1] - e[i]) / (p[i + 1] - p[i]))
    return dict(S_tot=S_tot, lam_R_tot=lR_tot, lam_F_tot=S_tot - lR_tot,
                S_mix=S_mix, lam_R_mix=lR_mix, lam_F_mix=S_mix - lR_mix,
                S_mix_sumrule=float(-np.sum(dem * dp)),
                lam_R_mix_sumrule=float(-np.sum(em * dem * dp)),
                eta_p=lR_mix / S_mix, D_mix=2 * lR_mix / S_mix - 1,
                p_start=float(p[0]), p_end=float(p[-1]), dp=float(p[-1] - p[0]),
                deps_per_dp=S_mix / float(p[-1] - p[0]),
                mix_share_R=lR_mix / lR_tot, eta_star=eta_star,
                path_rel_resid=float(np.max(np.abs(g[1:-1] - pr[1:-1])) / np.max(np.abs(pr))),
                monotone_p=bool(np.all(dp > 0)), ess_min=float(tab.ess.min()))


def between_lamR(w, x, d, e, K):
    edges = np.linspace(0.0, vd.D_MAX, K + 1)
    b = np.clip(np.digitize(d, edges) - 1, 0, K - 1)
    mu = w @ x
    Vb = np.zeros(w.shape[0])
    for j in range(K):
        m = b == j
        if not m.any():
            continue
        W = w[:, m].sum(axis=1)
        mj = np.divide(w[:, m] @ x[m], W, out=np.zeros_like(W), where=W > 0)
        Vb += np.where(W > 0, W * (mj - mu) ** 2, 0.0)
    return float(BETA * trap(e * Vb, e))


def ladder(w, x, d, e):
    return {f"lam_R_between_K{K}": between_lamR(w, x, d, e, K) for K in K_LADDER}


def at_states(tab):
    rows = []
    for s in REPORT_STATES:
        i = int(np.argmin(np.abs(tab.eta.to_numpy() - s)))
        assert abs(tab.eta.iloc[i] - s) < 1e-9, (s, tab.eta.iloc[i])
        rows.append(tab.iloc[i].to_dict())
    return pd.DataFrame(rows)


def resample(df, rng):
    anc = sorted(df.ancestor.unique())
    parts = []
    for a_ in rng.choice(anc, size=len(anc), replace=True):
        sub = df[df.ancestor == a_]
        blk = np.floor((sub.t_abs - sub.t_abs.min()) / vd.BLOCK_PS).astype(int).to_numpy()
        ub = np.unique(blk)
        for bb in rng.choice(ub, size=len(ub), replace=True):
            s = sub[blk == bb]
            if len(s):
                parts.append(s)
    return pd.concat(parts, ignore_index=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--summarize-only", action="store_true",
                    help="recompute intervals from saved boot_{B,I}.csv only")
    args = ap.parse_args()
    if args.summarize_only:
        write_intervals({d: pd.read_csv(OUT / f"boot_{d}.csv") for d in ("B", "I")})
        write_manifest()
        print("done (summarize-only)", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)

    A = centroid_part()
    (OUT / "centroid_full_path.json").write_text(json.dumps(A, indent=2))
    print(json.dumps(A, indent=2), flush=True)

    nov3 = pd.read_csv(NOV3).set_index("depth")
    eta_f = np.linspace(*WIN, 1001)
    eta_c = np.linspace(*WIN, 401)
    point, states, boots = {}, [], {}
    for k_dep, dep in enumerate(("B", "I")):
        df = vd.load(dep, restrict_to_d=True)
        fit = vd.fit(df)
        x, d = df.eps.to_numpy(float), df.d.to_numpy(float)
        tab_f, w_f = profile(df, fit, eta_f)
        tab_c, _ = profile(df, fit, eta_c)
        sf, sc = summarize(tab_f), summarize(tab_c)
        for k in ("S_mix", "lam_R_mix", "lam_R_tot"):
            assert abs(sf[k] - sc[k]) < 2e-3, (dep, k, sf[k], sc[k])
        # cross-checks against frozen outputs computed on the same pool
        n3 = nov3.loc[dep]
        assert abs(sf["lam_R_mix"] - n3.mixing_R) < 1e-6
        assert abs(sf["lam_F_mix"] - n3.mixing_F) < 1e-6
        assert abs(sf["lam_R_tot"] - n3.total_R) < 1e-6
        arch = pd.read_csv(PMF / f"pmf_twostate_{dep}.csv")
        st = at_states(tab_f)
        for _, r in st.iterrows():
            ar = arch[np.isclose(arch.alpha, r.eta)].iloc[0]
            assert abs(r.p - ar.p6) < 1e-6 and abs(r.deps - ar.deps6) < 1e-6
        sf.update(ladder(w_f, x, d, eta_f))
        sf.update(n_frames=int(len(df)), grid=len(eta_f))
        sf["coarse_minus_fine_S_mix"] = sc["S_mix"] - sf["S_mix"]
        point[dep] = sf
        tab_f.assign(depth=dep).to_csv(OUT / f"dense_window_{dep}.csv", index=False)
        states.append(st.assign(depth=dep))
        print(dep, json.dumps(sf, indent=1), flush=True)

        rng = np.random.default_rng(args.seed + k_dep)
        recs = []
        for r in range(args.boot):
            bs = resample(df, rng)
            try:
                fb = vd.fit(bs, f0=fit["f"])
                tb, wb = profile(bs, fb, eta_c)
            except Exception as exc:  # empty state or degenerate class
                print("skip", dep, r, exc, flush=True)
                continue
            s = summarize(tb)
            s.update(ladder(wb, bs.eps.to_numpy(float), bs.d.to_numpy(float), eta_c))
            sb = at_states(tb.iloc[[0, 200, 300, 350, 400]].reset_index(drop=True))
            for _, row in sb.iterrows():
                tag = f"{row.eta:.6f}"
                s[f"k3_{tag}"], s[f"k3mix_{tag}"] = row.kappa3, row.k3_mix
                s[f"p_{tag}"], s[f"deps_{tag}"] = row.p, row.deps
            s["rep"] = r
            recs.append(s)
            if (r + 1) % 25 == 0:
                print(dep, "rep", r + 1, "of", args.boot, flush=True)
        boots[dep] = pd.DataFrame(recs)
        boots[dep].to_csv(OUT / f"boot_{dep}.csv", index=False)
        print(dep, "replicates", len(recs), flush=True)

    pd.concat(states).to_csv(OUT / "states_window.csv", index=False)
    (OUT / "point.json").write_text(json.dumps(point, indent=2, default=float))

    if args.boot <= 0 or boots["B"].empty or boots["I"].empty:
        print("point estimates only", flush=True)
        return
    write_intervals(boots)
    write_manifest()
    print("done", flush=True)


def write_intervals(boots):
    """Percentile intervals; I-B paired by replicate index (independent draws)."""
    rows = []
    B, I = boots["B"].set_index("rep"), boots["I"].set_index("rep")
    common = B.index.intersection(I.index)
    num = [c for c in I.columns if c in B.columns
           and pd.api.types.is_numeric_dtype(I[c]) and not pd.api.types.is_bool_dtype(I[c])]
    for k in num:
        for tag, v in (("B", B[k]), ("I", I[k]),
                       ("I-B", I.loc[common, k].astype(float) - B.loc[common, k].astype(float))):
            v = pd.to_numeric(v, errors="coerce").dropna()
            if len(v) < 10:
                continue
            rows.append(dict(quantity=k, which=tag, n=len(v), median=v.median(),
                             lo=v.quantile(0.025), hi=v.quantile(0.975)))
    for dep, b in (("B", B), ("I", I)):
        rows.append(dict(quantity="monotone_p_fraction", which=dep, n=len(b),
                         median=float(b.monotone_p.astype(bool).mean()), lo=np.nan, hi=np.nan))
    pd.DataFrame(rows).to_csv(OUT / "intervals.csv", index=False)


def write_manifest():
    src = [DENSE, NOV3, vd.FRAMES, vd.MOM_A0, Path(vd.__file__), Path(__file__),
           *sorted((vd.BASE / "outputs").glob("mom_ancestor-*_*.csv")),
           PMF / "pmf_twostate_B.csv", PMF / "pmf_twostate_I.csv"]
    (OUT / "input_sha256.json").write_text(json.dumps({str(p): sha(p) for p in src}, indent=2))


if __name__ == "__main__":
    main()
