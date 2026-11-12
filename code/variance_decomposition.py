#!/usr/bin/env python3
"""Variance decomposition of the reaction gap along d(OH-e), per alpha.

Scientific statement
--------------------
A KL chain rule of the form D_KL(p_T||p_R) = D_KL(p_T(d)||p_R(d)) + E[...]
is NOT usable for this system. The two electronic endpoints are disjoint in d:
at alpha=0 the excess density sits on the hydroxide (median d = 0.66 A in B,
0.87 A in I, max 2.07/4.25 A), while at alpha=1 the electron is separated
(median 3.04 A in B with a 10 A tail). The R-side density at large d is zero by
construction, so the population KL diverges and any finite value is a binning
artifact. There is no cross-endpoint overlap in this coordinate, so that
decomposition is ill-posed rather than merely imprecise.

What is well posed is the law of total variance at each alpha, inside one
equilibrium ensemble:

    V_a = E_{p_a(d)} Var(eps | d)  +  Var_{p_a(d)} E(eps | d)
        = V_within(a)             +  V_between(a)

Both terms are finite for every a, require no cross-endpoint support, and are
exact. Because dV/da = -beta*kappa3, integrating with the exact weight of the
directed reorganization splits lambda_R and lambda_F identically:

    lambda_R = beta*int_0^1 a*V_a da
             = beta*int a*V_within da  +  beta*int a*V_between da
    lambda_F = beta*int (1-a)*V_a da
             = beta*int (1-a)*V_within da + beta*int (1-a)*V_between da

A between-term excess means the interface changes WHICH d values are populated
(population selection). A within-term excess means, at fixed d, the environment
changes the gap response itself (conditional-response change). This is the
question the KL decomposition was meant to answer, asked in a form that has an
answer.

The bin count K is part of the estimand: V_between grows with K as the
partition resolves the conditional mean, saturating at the scale on which d
actually controls eps. The K ladder therefore tests whether a low-dimensional
d dependence exists, rather than presupposing one.

Inputs: MBAR weights at every alpha on the frame pool that carries d.
Outputs: per (depth, K) scalar table; per-alpha V_within/V_between; bootstrap.
"""
from __future__ import annotations

import argparse
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

from pathlib import Path

import numpy as np
import pandas as pd

KB = 8.617333262145e-5
T = 330.0
BETA = 1.0 / (KB * T)

RUNS = Path("/public/home/yyang/workspace/hydrated-electron/04.mlmd/"
            "03.finite-reorganization/04_models/transfer_validation/runs")
BASE = RUNS / "20261025_hrex_mbar_v1"
FRAMES = BASE / "outputs/frames.csv.gz"
MOM_A0 = BASE / "outputs/mom_fixed_alpha0.csv"

BIN_LADDER = (2, 4, 6, 8, 10, 12, 16, 20, 24)
BLOCK_PS = 5.0
CUT_PS = 50.0
D_MAX = 14.0


def load_d():
    parts = []
    for f in sorted((BASE / "outputs").glob("mom_ancestor-*_*.csv")):
        parts.append(pd.read_csv(f, usecols=["run_id", "step", "depth",
                                             "oh_e_distance_A", "ok"]))
    parts.append(pd.read_csv(MOM_A0, usecols=["run_id", "step", "depth",
                                              "oh_e_distance_A", "ok"]))
    d = pd.concat(parts, ignore_index=True)
    d = d[(d.ok == True) & d.oh_e_distance_A.notna()]        # noqa: E712
    d = d.rename(columns={"oh_e_distance_A": "d"})
    d = d.drop_duplicates(subset=["run_id", "step"])
    return d[["run_id", "step", "depth", "d"]]


def load(depth, cut_ps=CUT_PS, restrict_to_d=True):
    """Frame pool for one depth.

    restrict_to_d keeps only rows that carry a d(OH-e) descriptor and refits
    nothing; the caller fits MBAR on the returned pool. Keeping one pool for
    both the weights and the decomposition is required: fitting weights on all
    frames and decomposing on the 9 percent that carry d mixes two different
    measures. With restrict_to_d=True the pool is the same ensemble the
    manuscript tables use.
    """
    df = pd.read_csv(FRAMES)
    df = df[df.depth == depth].copy()
    df["t_abs"] = df.step.to_numpy(float) * 5.0e-4
    df = df[df.t_abs >= cut_ps].copy()
    df["alpha_grid"] = df.alpha.round(6)
    dd = load_d()
    dd = dd[dd.depth == depth][["run_id", "step", "d"]]
    df = df.merge(dd, on=["run_id", "step"], how="left")
    if restrict_to_d:
        df = df[df.d.notna()].copy()
    return df


def mbar_weights(eps, alphas, u0, max_iter=8000, tol=1e-10, f0=None):
    states = np.array(sorted(set(np.round(alphas, 8))))
    K = len(states)
    idx = np.searchsorted(states, np.round(alphas, 8))
    be = BETA * eps
    U = u0[:, None] + states[None, :] * be[:, None]
    U -= U.min(axis=1, keepdims=True)
    counts = np.bincount(idx, minlength=K).astype(float)
    if np.any(counts == 0):
        raise ValueError("empty state: " + str(states[counts == 0]))
    f = np.zeros(K) if f0 is None else np.asarray(f0, float).copy()
    for _ in range(max_iter):
        log_den = np.logaddexp.reduce(
            f[None, :] - U + np.log(counts)[None, :], axis=1)
        f_new = -np.logaddexp.reduce(-U - log_den[:, None], axis=0)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    log_den = np.logaddexp.reduce(f[None, :] - U + np.log(counts)[None, :], axis=1)
    W = np.exp(f[None, :] - U - log_den[:, None])
    return dict(states=states, f=f, weights=W, counts=counts)


def fit(df, f0=None):
    eps = df.eps.to_numpy(float)
    a = df.alpha_grid.to_numpy(float)
    u0 = BETA * (df.c0.to_numpy(float) - df.c0.mean())
    return mbar_weights(eps, a, u0, f0=f0)


def split_variance(eps, d, w, edges, nbin):
    """Law of total variance at one alpha. Finite by construction."""
    m = np.isfinite(d) & np.isfinite(eps) & (w > 0)
    eps, d, w = eps[m], d[m], w[m]
    b = np.clip(np.digitize(d, edges) - 1, 0, nbin - 1)
    mu = float(np.sum(w * eps) / np.sum(w))
    within = between = 0.0
    rows = []
    for j in range(nbin):
        mj = b == j
        if not np.any(mj):
            rows.append(dict(bin=j, w=0.0, mean=np.nan, var=np.nan, n=0))
            continue
        wj = w[mj]
        sw = float(wj.sum())
        wb = sw / np.sum(w)
        mj_eps = float(np.sum(wj * eps[mj]) / sw)
        vj = float(np.sum(wj * (eps[mj] - mj_eps) ** 2) / sw)
        within += wb * vj
        between += wb * (mj_eps - mu) ** 2
        rows.append(dict(bin=j, w=wb, mean=mj_eps, var=vj, n=int(mj.sum())))
    return mu, within, between, pd.DataFrame(rows)


def decompose_all(df, res, nbin):
    eps = df.eps.to_numpy(float)
    d = df.d.to_numpy(float)
    edges = np.linspace(0.0, D_MAX, nbin + 1)
    per = []
    for k, a in enumerate(res["states"]):
        w = res["weights"][:, k]
        mu, wi, be, tab = split_variance(eps, d, w, edges, nbin)
        per.append(dict(alpha=float(a), mu=mu, V=wi + be, V_within=wi,
                        V_between=be, between_share=be / (wi + be)
                        if (wi + be) > 0 else np.nan))
    tab_all = pd.DataFrame(per)

    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")

    def integrate(y, weight):
        o = np.argsort(tab_all.alpha.to_numpy())
        aa = tab_all.alpha.to_numpy()[o]
        yy = np.asarray(y)[o]
        return float(_trapz(yy * weight(aa), aa))

    one = np.ones_like
    # lambda_R = beta*int_0^1 eta*V_eta d eta ; lambda_F = beta*int (1-eta)*V d eta
    # The eta factor is what makes the reverse work weight the product side.
    wR = lambda a: a
    wF = lambda a: 1.0 - a
    lam_R = BETA * integrate(tab_all.V, wR)
    lam_F = BETA * integrate(tab_all.V, wF)
    lR_w = BETA * integrate(tab_all.V_within, wR)
    lR_b = BETA * integrate(tab_all.V_between, wR)
    lF_w = BETA * integrate(tab_all.V_within, wF)
    lF_b = BETA * integrate(tab_all.V_between, wF)

    return dict(nbin=nbin, lam_R=lam_R, lam_F=lam_F,
                lam_R_within=lR_w, lam_R_between=lR_b,
                lam_F_within=lF_w, lam_F_between=lF_b,
                check_R=lam_R - (lR_w + lR_b),
                check_F=lam_F - (lF_w + lF_b),
                between_share_R=lR_b / lam_R if lam_R else np.nan), tab_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", required=True, choices=["B", "I"])
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--boot-start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261028)
    ap.add_argument("--out", default="outputs/vd")
    ap.add_argument("--point-only", action="store_true")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df = load(args.depth)
    res = fit(df)
    f0 = res["f"]

    def one_pass(frame, label, rep):
        r = fit(frame, f0=f0)
        rows = []
        for nb in BIN_LADDER:
            s, _ = decompose_all(frame, r, nb)
            s.update(label=label, rep=rep, depth=args.depth)
            rows.append(s)
        return pd.DataFrame(rows), r

    point, res = one_pass(df, "point", -1)
    point.to_csv(f"{args.out}_point_{args.depth}.csv", index=False)
    # alpha-resolved table at the reference bin count
    _, ref = decompose_all(df, res, 8)
    ref.assign(depth=args.depth).to_csv(
        f"{args.out}_alpha_{args.depth}.csv", index=False)
    print(point[["nbin", "lam_R", "lam_R_within", "lam_R_between",
                 "between_share_R", "check_R"]].to_string(index=False))

    if args.point_only or args.boot <= 0:
        return

    rng = np.random.default_rng(args.seed + args.boot_start)
    anc = sorted(df.ancestor.unique())
    acc = []
    for r in range(args.boot):
        pick = rng.choice(anc, size=len(anc), replace=True)
        parts = []
        for i, a_ in enumerate(pick):
            sub = df[df.ancestor == a_]
            blk = np.floor((sub.t_abs - sub.t_abs.min()) / BLOCK_PS).astype(int)
            ub = np.unique(blk)
            bp = rng.choice(ub, size=len(ub), replace=True)
            for j, bb in enumerate(bp):
                s = sub[blk == bb]
                if len(s):
                    parts.append(s.assign(sim_id=f"{a_}:{i}:{bb}:{j}"))
        bs = pd.concat(parts, ignore_index=True)
        bs["alpha_grid"] = bs.alpha.round(6)
        try:
            sb, _ = one_pass(bs, "boot", r)
        except Exception:
            continue
        acc.append(sb)
    out = pd.concat(acc, ignore_index=True)
    p = f"{args.out}_boot_{args.depth}_{args.boot_start:05d}.csv"
    out.to_csv(p, index=False)
    print("wrote", p, len(out))


if __name__ == "__main__":
    main()
