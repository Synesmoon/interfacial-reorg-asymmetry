#!/usr/bin/env python3
"""Reproduce Figures 1–5 and S1–S18 from the public data repository.

Run from the repository or from the adjacent manuscript folder.
Select panels with --figures Figure_3 Figure_S9, or all SI figures with --only si.
Use --output to choose a destination and --png to include raster previews.
"""
from __future__ import annotations

import argparse
import os
import sys
from functools import lru_cache
from pathlib import Path
import gc

import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colorbar import Colorbar
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import PchipInterpolator
from matplotlib.patches import Patch


from scipy.integrate import trapezoid

HERE = Path(__file__).resolve().parent
IN_REPO = (HERE.parent / "data/trajectory").is_dir()
ROOT = HERE.parent if IN_REPO else HERE.parent / "interfacial-reorg-asymmetry"
ROOT = Path(os.environ.get("REORG_REPO", ROOT)).expanduser().resolve()
DATA = ROOT / "data"
THERMO = DATA / "thermodynamics"
THERMO_CSV = THERMO / "thermo_full.csv"
LAMBDA_CSV = THERMO / "lambda_full.csv"
BOOT_CSV = THERMO / "bootstrap_full.csv"
DENSE_PATH_CSV = THERMO / "dense_path_full.csv"
HREX = DATA / "trajectory"
FRAMES = HREX / "frames.csv.gz"
STATION = HREX / "stationarity_by_run.csv"
ALPHA_ERR = HREX / "per_alpha_errors.csv"
DENS = DATA / "density_validation/matched_records.csv"
PMF = DATA / "population"
STATEDEC = DATA / "electronic_structure/state_decomposition.csv"
FF = DATA / "electronic_structure/finite-field-dft.csv"
SCHEDULE = DATA / "figure_assets/schedule_raster.png"
SPINDENSITY = DATA / "figure_assets/spindensity_raster.png"
MID = DATA / "three_depths"
SUMRULE = DATA / "sumrule"
PNG = False
PANEL_RECTS = {}

# --------------------------------------------------------------------------
# style: the single place where colour, size and font are set
# --------------------------------------------------------------------------
STYLE = dict(
    colour={"B": "#0072B2", "I": "#D55E00"},
    marker={"B": "o", "I": "s"},
    linestyle={"B": (0, (4.0, 2.2)), "I": "-"},
    label={"B": "B", "I": "I"},
    lw=2.5, lw_thin=1.0, ms=4.2, ms_big=5.0,
    fs_base=9.0, fs_label=10.0, fs_tick=8.5, fs_legend=8.5, fs_ann=8.5,
    panel_letter=11.0,
    fig_single=(6.5, 4.8),
    fig_pair=(7.1, 3.15),
    fig_quad=(7.1, 4.55),
    fig_triple=(7.1, 2.75),
    band_alpha=0.18,
    dpi=1200,
)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"],
    "font.size": STYLE["fs_base"],
    "axes.labelsize": STYLE["fs_label"],
    "axes.linewidth": 0.8,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "xtick.labelsize": STYLE["fs_tick"],
    "ytick.labelsize": STYLE["fs_tick"],
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "legend.fontsize": STYLE["fs_legend"],
    "legend.frameon": False,
    "legend.handlelength": 2.0,
    "legend.borderpad": 0.2,
    "legend.labelspacing": 0.28,
    "lines.linewidth": STYLE["lw"],
    "lines.markersize": STYLE["ms"],
    "mathtext.fontset": "dejavusans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "standard",
    "figure.dpi": 1200,
})

C, M, LS, LBL = STYLE["colour"], STYLE["marker"], STYLE["linestyle"], STYLE["label"]
DEPTHS = ("B", "I")

# display range per environment in panel 4(a); the fit window is 2-9 A for both
DISPLAY_D = {"B": (2.0, 7.0), "I": (4.0, 10.0)}

BETA = 1.0 / (8.617333262e-5 * 330.0)
WINDOW = (0.875, 0.984375)

# --------------------------------------------------------------------------
# io: read once, prune columns, cache
# --------------------------------------------------------------------------
_CACHE: dict[str, pd.DataFrame] = {}


def _cached(key, fn):
    if key not in _CACHE:
        _CACHE[key] = fn()
    return _CACHE[key]


@lru_cache(maxsize=None)
def thermo() -> pd.DataFrame:
    t = pd.read_csv(THERMO_CSV, usecols=["alpha", "depth", "n", "mean", "var", "kappa3", "ess"])
    return t.sort_values(["depth", "alpha"]).reset_index(drop=True)


@lru_cache(maxsize=None)
def dense_path() -> pd.DataFrame:
    t = pd.read_csv(DENSE_PATH_CSV, usecols=["alpha", "depth", "f", "mean", "var", "kappa3", "ess"])
    return t.sort_values(["depth", "alpha"]).reset_index(drop=True)


@lru_cache(maxsize=None)
def frames() -> pd.DataFrame:
    """Frames after the stationarity cut, with the geometry descriptors merged."""
    fr = pd.read_csv(FRAMES, usecols=["run_id", "ancestor", "depth", "step",
                                      "alpha_grid", "eps"])
    st = pd.read_csv(STATION, usecols=["run_id", "cut_ps"])
    fr = fr.merge(st, on="run_id", how="left")
    fr["t_abs"] = fr["step"].to_numpy(np.float32) * np.float32(5.0e-4)
    fr = fr[fr.t_abs >= fr.cut_ps]
    mom = pd.concat(
        [pd.read_csv(p, usecols=["run_id", "step", "oh_e_distance_A", "rg_A"])
         for p in sorted(HREX.glob("mom_*.csv"))],
        ignore_index=True)
    fr = fr.merge(mom, on=["run_id", "step"], how="inner")
    for c in ("alpha_grid", "eps", "oh_e_distance_A", "rg_A"):
        fr[c] = fr[c].astype(np.float32)
    return fr.reset_index(drop=True)


@lru_cache(maxsize=None)
def density_validation() -> pd.DataFrame:
    return pd.read_csv(DENS, usecols=["depth", "included", "alpha", "d_model_A",
                                      "d_dft_A", "rg_model_A", "rg_dft_A"]).query(
                                          "included == True")


@lru_cache(maxsize=None)
def alpha_errors() -> pd.DataFrame:
    """Interval widths of the earlier resampling of the same archive.

    The 10-29 table keeps these widths and moves their centres onto its own
    points, so the bars must be rebuilt rather than read off this file.
    """
    return pd.read_csv(ALPHA_ERR, usecols=["depth", "alpha", "mean", "var",
                                           "mean_lo", "mean_hi", "var_lo", "var_hi"])


@lru_cache(maxsize=None)
def lambda_table() -> pd.DataFrame:
    return pd.read_csv(LAMBDA_CSV, usecols=["depth", "lam_F_mean", "lam_R_mean",
                                            "lam_F_var", "lam_R_var",
                                            "eta_centroid_var", "eta_centroid_mean"])


@lru_cache(maxsize=None)
def bootstrap() -> pd.DataFrame:
    """200-replicate intervals of the 2026-10-30 run, one row per quantity."""
    return pd.read_csv(BOOT_CSV, usecols=["depth", "quantity", "lo", "hi", "median", "n_ok"])


@lru_cache(maxsize=None)
def gap_frames() -> pd.DataFrame:
    """Post-cut frames with the gap only, for the p(eps) spectra.

    No moment merge: the spectra are one number per frame and the descriptor
    subsample would throw away nine tenths of them.
    """
    fr = pd.read_csv(FRAMES, usecols=["run_id", "depth", "step", "alpha_grid", "eps"])
    st = pd.read_csv(STATION, usecols=["run_id", "cut_ps"])
    fr = fr.merge(st, on="run_id", how="left")
    fr["t_abs"] = fr["step"].to_numpy(np.float32) * np.float32(5.0e-4)
    fr = fr[fr.t_abs >= fr.cut_ps]
    fr["alpha_grid"] = fr["alpha_grid"].astype(np.float32)
    return fr.reset_index(drop=True)


@lru_cache(maxsize=None)
def finite_field() -> pd.DataFrame:
    return pd.read_csv(FF, usecols=["depth", "alpha", "oh_e", "s", "usable", "seam"])


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def save(fig, path: Path, panel_axes=None, panel_ids=None, row_groups=None,
         require_panel_labels=True):
    """Write a PDF and optionally a PNG preview.

    Every visible Axes must carry both axis labels. A panel whose numbers cannot
    be read off the canvas is a defect, so this raises instead of writing it.
    Colorbar axes are not panels: they are labelled through the mappable, and
    carry a single label by design.
    """
    for i, ax in enumerate(fig.axes):
        if not ax.get_visible() or isinstance(getattr(ax, "_colorbar", None), Colorbar):
            continue
        if ax.get_label() == "<inset>":
            # an inset is not a panel: its axes are explained by the caption and
            # by the axes it sits in, and labelling it would not fit
            continue
        if ax.get_label() == "<image>":
            # a drawing has no axes to label
            continue
        missing = [name for name, get in (("xlabel", ax.get_xlabel), ("ylabel", ax.get_ylabel))
                   if not get().strip()]
        if missing:
            raise RuntimeError(
                f"{path.name}: axes {i} has no {' and no '.join(missing)}; "
                "every panel must label both axes")
    path.parent.mkdir(parents=True, exist_ok=True)

    if panel_axes is not None:
        boxes = np.array([a.get_position().bounds for a in panel_axes])
        if len(boxes) != len(panel_ids) or (boxes[:, 2:] <= 0).any():
            raise ValueError(f"Invalid panel layout in {path}")
        for indices in row_groups or []:
            row = boxes[[panel_ids.index(k) for k in indices]]
            if not np.allclose(row[:, [1, 3]], row[0, [1, 3]], atol=1e-6):
                raise ValueError(f"Misaligned panels in {path}")
        PANEL_RECTS[path.stem] = boxes
        if {"Figure_3","Figure_4"}.issubset(PANEL_RECTS):
            np.testing.assert_allclose(PANEL_RECTS["Figure_3"], PANEL_RECTS["Figure_4"])
    # crop to the content, as the earlier pipelines did: the explicit margins
    # above set the spacing inside the figure, not a white border around it
    tight = dict(bbox_inches="tight", pad_inches=0.05)
    fig.savefig(path, dpi=STYLE["dpi"], **tight)
    if PNG:
        fig.savefig(path.with_suffix(".png"), dpi=STYLE["dpi"], **tight)
    plt.close(fig)


def letter(ax, s):
    ax.text(-0.175, 1.045, s, transform=ax.transAxes, fontsize=STYLE["panel_letter"],
            fontweight="bold", va="top", ha="left")


def curve(ax, x, y, dep, **kw):
    kw.setdefault("color", C[dep])
    kw.setdefault("ls", LS[dep])
    kw.setdefault("lw", STYLE["lw"])
    kw.setdefault("marker", M[dep])
    kw.setdefault("ms", STYLE["ms"])
    return ax.plot(x, y, **kw)[0]


def env_legend(ax, loc="best", ncol=1, **kw):
    h = [Line2D([], [], color=C[d], ls=LS[d], marker=M[d], ms=STYLE["ms"],
                lw=STYLE["lw"], label=LBL[d]) for d in DEPTHS]
    return ax.legend(handles=h, loc=loc, ncol=ncol, **kw)


def series(dep: str, col: str):
    t = thermo()
    g = t[t.depth == dep].sort_values("alpha")
    return g.alpha.to_numpy(float), g[col].to_numpy(float)


def cumulative_V(dep):
    """Cumulative S(eta), lambda_F(eta), lambda_R(eta) and D(eta) from V(eta)."""
    g = dense_path().query("depth == @dep")
    a, V = g.alpha.to_numpy(float), g["var"].to_numpy(float)
    dS = 0.5 * (V[1:] + V[:-1]) * np.diff(a)
    dR = 0.5 * (a[1:] * V[1:] + a[:-1] * V[:-1]) * np.diff(a)
    dF = 0.5 * ((1 - a[1:]) * V[1:] + (1 - a[:-1]) * V[:-1]) * np.diff(a)
    S = BETA * np.concatenate([[0.0], np.cumsum(dS)])
    R = BETA * np.concatenate([[0.0], np.cumsum(dR)])
    F = BETA * np.concatenate([[0.0], np.cumsum(dF)])
    with np.errstate(divide="ignore", invalid="ignore"):
        D = np.where(S > 1e-12, (R - F) / S, np.nan)
    return a, S, F, R, D


# --------------------------------------------------------------------------
# main-text panels
# --------------------------------------------------------------------------
def panel_variance(ax):
    """Gap variance along the interpolation, against the constant-V null."""
    for dep in DEPTHS:
        a, V = series(dep, "var")
        curve(ax, a, V, dep)
        ax.axhline(V.mean(), color=C[dep], lw=STYLE["lw_thin"], ls=":", alpha=0.8)
    ax.set_xlim(-0.045, 1.045)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"gap variance $V_\eta$ (eV$^2$)")
    h = [Line2D([], [], color=C[d], ls=LS[d], marker=M[d], ms=STYLE["ms"],
                lw=STYLE["lw"], label=LBL[d]) for d in DEPTHS]
    h.append(Line2D([], [], color="0.45", ls=":", lw=STYLE["lw_thin"],
                    label=r"$\eta$-average"))
    ax.legend(handles=h, loc="upper left")


def panel_coordinates(ax):
    """The two directional works integrated along the interpolation."""
    for dep in DEPTHS:
        a, S, F, R, D = cumulative_V(dep)
        ax.plot(a, F, color=C[dep], ls=LS[dep], lw=STYLE["lw"])
        ax.plot(a, R, color=C[dep], ls=LS[dep], lw=STYLE["lw"])
        sampled_a, _ = series(dep, "var")
        ax.scatter(sampled_a, np.interp(sampled_a, a, F), marker=M[dep],
                   s=STYLE["ms"] ** 2, facecolors="white", edgecolors=C[dep],
                   linewidths=0.8, zorder=4)
        ax.scatter(sampled_a, np.interp(sampled_a, a, R), marker=M[dep],
                   s=STYLE["ms"] ** 2, facecolors=C[dep], edgecolors=C[dep],
                   linewidths=0.6, zorder=4)
    ax.set_xlim(-0.045, 1.045)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"work integrated to $\eta$ (eV)")
    h = [Line2D([], [], color=C[d], ls=LS[d], marker=M[d], ms=STYLE["ms"],
                lw=STYLE["lw"], label=LBL[d]) for d in DEPTHS]
    h.append(Line2D([], [], color="0.45", ls="", marker="o", ms=STYLE["ms"],
                    mfc="white", mew=0.9, label=r"open: $\lambda_F$"))
    h.append(Line2D([], [], color="0.45", ls="", marker="o", ms=STYLE["ms"],
                    label=r"filled: $\lambda_R$"))
    ax.legend(handles=h, loc="upper left", ncol=1, handletextpad=0.5)


def panel_skewness(ax):
    """Gap skewness along the interpolation."""
    for dep in DEPTHS:
        a, k3 = _k3(dep)
        _, V = series(dep, "var")
        curve(ax, a, k3 / V ** 1.5, dep)
    ax.axhline(0, color="0.6", lw=STYLE["lw_thin"])
    ax.set_xlim(-0.045, 1.045)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"gap skewness $\gamma_1$")
    ax.margins(y=0.12)
    env_legend(ax, loc="upper left")


def panel_pd(ax):
    """MBAR-weighted separation density at eta=0.96875, on the p6 pool.

    The reflected Gaussian kernel has the same 0.40 A bandwidth in both
    environments. All descriptor-bearing post-cut frames enter the fit.
    """
    density, _ = separation_density()
    for dep in DEPTHS:
        s = density[density.depth == dep]
        ax.fill_between(s.distance_A, 0, s.density, color=C[dep], alpha=0.25, lw=0)
        ax.plot(s.distance_A, s.density, color=C[dep], ls=LS[dep], lw=STYLE["lw"])
    ax.axvline(6, color="0.6", lw=STYLE["lw_thin"], ls=":")
    ax.text(0.96, 0.95, r"$\eta=0.96875$", transform=ax.transAxes,
            ha="right", va="top", fontsize=STYLE["fs_ann"])
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$p(d)$ ($\mathrm{\AA}^{-1}$)")


@lru_cache(maxsize=None)
def separation_density():
    """Density plus provenance checks against the frozen Fig. 3b population."""
    vd_scripts = ROOT / "code"
    if str(vd_scripts) not in sys.path:
        sys.path.insert(0, str(vd_scripts))
    import variance_decomposition as vd

    alpha, bandwidth = 0.96875, 0.40
    tables, checks = [], {}
    for dep in DEPTHS:
        pool = vd.load(dep, cut_ps=50.0, restrict_to_d=True)
        # Fixed-alpha runs share a run_id; the trajectory path identifies
        # the actual run independently of that display identifier.
        if pool.duplicated(["xyz_path", "step"]).any():
            raise ValueError(f"{dep}: duplicate frame identifiers")
        fit = vd.fit(pool)
        selected = np.flatnonzero(np.isclose(fit["states"], alpha, rtol=0, atol=1e-9))
        if len(selected) != 1:
            raise ValueError(f"{dep}: requested Hamiltonian is absent or ambiguous")
        weights = fit["weights"][:, selected[0]]
        distance = pool.d.to_numpy(float)
        if not (np.isfinite(distance).all() and (distance >= 0).all()
                and np.isfinite(weights).all() and (weights >= 0).all()):
            raise ValueError(f"{dep}: invalid distances or MBAR weights")
        weight_sum = float(weights.sum())
        if not np.isclose(weight_sum, 1.0, rtol=0, atol=1e-8):
            raise ValueError(f"{dep}: MBAR weights do not normalize: {weight_sum}")
        weights = weights / weight_sum
        population = float(weights[distance > 6.0].sum())
        frozen = pmf_twostate(dep)
        frozen = frozen[np.isclose(frozen.alpha, alpha, rtol=0, atol=1e-9)]
        if len(frozen) != 1 or abs(population - float(frozen.p6.iloc[0])) > 1e-8:
            raise ValueError(f"{dep}: population disagrees with frozen Fig. 3b")

        grid = np.arange(0.0, np.ceil(distance.max() + 6 * bandwidth) + 0.01, 0.01)
        z = (grid[:, None] - distance[None, :]) / bandwidth
        zr = (grid[:, None] + distance[None, :]) / bandwidth
        density = ((np.exp(-0.5 * z * z) + np.exp(-0.5 * zr * zr)) @ weights
                   / (np.sqrt(2 * np.pi) * bandwidth))
        area = float(trapezoid(density, grid))
        if abs(area - 1.0) > 1e-8:
            raise ValueError(f"{dep}: reflected density does not normalize: {area}")
        shown = grid <= 14.0
        checks[dep] = dict(alpha=alpha, bandwidth_A=bandwidth,
                           frame_count=len(pool), weight_sum=weight_sum,
                           separated_population=population,
                           frozen_population=float(frozen.p6.iloc[0]),
                           density_integral=area,
                           mass_displayed_0_to_14_A=float(trapezoid(density[shown], grid[shown])),
                           sampled_target_frames=int((np.abs(pool.alpha_grid-alpha) < 1e-7).sum()),
                           excluded_from_selected_pool=0)
        tables.append(pd.DataFrame(dict(depth=dep, alpha=alpha,
                                         distance_A=grid, density=density)))
    return pd.concat(tables, ignore_index=True), checks


def state_decomp():
    return _cached("statedecomp", lambda: pd.read_csv(STATEDEC))


def pmf_grid(dep: str):
    return _cached(f"pmfgrid{dep}",
                   lambda: pd.read_csv(PMF / f"pmf_grid_{dep}.csv"))


def pmf_twostate(dep: str):
    return _cached(f"pmftwo{dep}",
                   lambda: pd.read_csv(PMF / f"pmf_twostate_{dep}.csv"))


def pmf_boot(dep: str):
    return _cached(f"pmfboot{dep}",
                   lambda: pd.read_csv(PMF / f"pmf_twostate_boot_{dep}.csv"))


def panel_pmf_env(dep):
    """Free energy along d for one environment, one panel.

    The two states are drawn on the same axis so the barrier that separates the
    compact and the separated basin can be read off directly; the zero of each
    curve is its own minimum, which is what the surface is tabulated against.
    """
    def draw(ax):
        top = 0.0
        for a, lw, alpha in ((0.9375, STYLE["lw_thin"], 0.55),
                             (1.0, STYLE["lw"], 1.0)):
            g = pmf_grid(dep)
            s = g[np.abs(g.alpha - a) < 1e-9].sort_values("d")
            s = s[(s.d >= 1.0) & np.isfinite(s.F)]
            x = s.d.to_numpy(float)
            y = s.F.to_numpy(float)
            # the surface is tabulated on 1 A bins; a monotone cubic through
            # those values removes the corners without moving a single value
            xx = np.linspace(x.min(), x.max(), 400)
            ax.plot(xx, PchipInterpolator(x, y)(xx), color=C[dep], ls=LS[dep],
                    lw=lw, alpha=alpha, solid_capstyle="round")
            i = int(np.argmin(y))
            ax.plot(x[i], y[i], marker="o", ms=STYLE["ms_big"] * 0.9,
                    ls="", mfc="white", mec=C[dep], mew=1.0, alpha=alpha, zorder=3)
            top = max(top, float(y.max()))
        ax.axvline(6.0, color="0.6", lw=STYLE["lw_thin"], ls=":", zorder=0)
        ax.set_xlim(1.0, 13.8)
        ax.set_ylim(-0.05 * top, top * 1.15)
        ax.set_xlabel(r"$d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")
        ax.set_ylabel(r"$F(\eta,d)-F_{\min}$ (eV)")
        ax.annotate("interior" if dep == "B" else "interface",
                    xy=(0.04, 0.94), xycoords="axes fraction", va="top",
                    fontsize=STYLE["fs_ann"], color=C[dep])
        h = [Line2D([], [], color=C[dep], ls=LS[dep],
                    lw=STYLE["lw"] if a == 1.0 else STYLE["lw_thin"],
                    alpha=1.0 if a == 1.0 else 0.55, label=rf"$\eta={a:g}$")
             for a in (0.9375, 1.0)]
        ax.legend(handles=h, loc="upper left" if dep == "B" else "upper right",
                  bbox_to_anchor=(0.0 if dep == "B" else 1.0, 0.855),
                  handlelength=2.2)
    return draw


def panel_pmf_bulk(ax):
    panel_pmf_env("B")(ax)


def panel_pmf_iface(ax):
    panel_pmf_env("I")(ax)


def panel_pd_states(ax):
    """Separation distribution at the three states of the crossover.

    The table stores 1 A bin masses, and joining those with straight segments
    puts a corner at every bin. A monotone cubic through the same values has no
    overshoot and no invented extremum, so the shape is the table's. The three
    states are drawn with one line width each, and the colour still carries the
    environment.
    """
    states = ((0.9375, STYLE["lw_thin"], 0.45),
              (0.96875, 1.7 * STYLE["lw_thin"], 0.75),
              (1.0, STYLE["lw"], 1.0))
    top = 0.0
    for a, lw, alpha in states:
        for dep in DEPTHS:
            g = pmf_grid(dep)
            s = g[np.abs(g.alpha - a) < 1e-9].sort_values("d")
            s = s[(s.d >= 1.0) & (s.d <= 13.0) & np.isfinite(s["mass"])]
            x = s.d.to_numpy(float)
            y = s["mass"].to_numpy(float)
            xx = np.linspace(x.min(), x.max(), 400)
            ax.plot(xx, PchipInterpolator(x, y)(xx), color=C[dep], ls=LS[dep], lw=lw,
                    alpha=alpha, solid_capstyle="round")
            top = max(top, float(y.max()))
    ax.axvline(6, color="0.6", lw=STYLE["lw_thin"], ls=":")
    ax.set_xlim(1, 13)
    ax.set_ylim(-0.05 * top, top * 1.10)
    ax.set_xlabel(r"$d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$p(\eta,d)$ ($\mathrm{\AA}^{-1}$)")
    # grouped by environment so that the two legend columns are one depth each
    h = [Line2D([], [], color=C[d], ls=LS[d], lw=lw, alpha=alpha,
                label=rf"{LBL[d]}, $\eta={a:g}$")
         for d in DEPTHS for a, lw, alpha in states]
    ax.legend(handles=h, loc="upper right", ncol=2, columnspacing=0.8)


def panel_pfar(ax):
    """Separated population at the 6 A dividing surface."""
    ax.axvspan(0.9375, 0.96875, color="0.92", lw=0, zorder=0)
    ax.axhline(0.5, color="0.6", lw=STYLE["lw_thin"], ls=":", zorder=1)
    for dep in DEPTHS:
        t = pmf_twostate(dep).sort_values("alpha")
        t = t[t.alpha >= 0.75]
        b = pmf_boot(dep)
        lo, hi = [], []
        for a in t.alpha:
            v = b[np.abs(b.alpha - a) < 1e-9].p6.dropna().to_numpy()
            lo.append(np.percentile(v, 2.5))
            hi.append(np.percentile(v, 97.5))
        lo, hi = np.asarray(lo), np.asarray(hi)
        ax.fill_between(t.alpha, lo, hi, color=C[dep],
                        alpha=STYLE["band_alpha"], lw=0)
        curve(ax, t.alpha, t.p6, dep)
    ax.set_xlim(0.72, 1.02)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"$p(\eta)$")
    env_legend(ax, loc="upper left")


# Fig. S18. Constant-contrast limit of the population-transfer sum rule.
# (Delta in eV, G1/kBT) as quoted in the manuscript, beta in inverse eV.
TWO_STATE = {"B": (1.0895, 0.70), "I": (1.3011, -2.65)}
BETA_5 = 35.17


def two_state(eta, g, delta):
    """Separated fraction at dimensionless product-state balance g."""
    return 1.0 / (1.0 + np.exp(g + BETA_5 * delta * (1.0 - eta)))


def works(g, delta):
    """Return p1 and the reverse and forward exchange works on 0 <= eta <= 1."""
    p0, p1 = two_state(0, g, delta), two_state(1, g, delta)
    occ = (np.logaddexp(0, -g) - np.logaddexp(0, -g - BETA_5 * delta)) / BETA_5
    return p1, delta * p1 - occ, occ - delta * p0


def panel_two_state_population(ax):
    eta = np.linspace(0, 1, 601)
    ax.axhline(0.5, color="0.6", ls=":", lw=STYLE["lw_thin"], zorder=0)
    for dep, (delta, g) in TWO_STATE.items():
        p = two_state(eta, g, delta)
        curve(ax, eta, p, dep, markevery=[len(eta) - 1], ms=STYLE["ms_big"],
              mfc="white", zorder=3 if dep == "B" else 2,
              label=rf"{dep}  $\Delta={delta:.2f}$ eV, $G_1={g:+.2f}\,k_BT$")
    ax.set(xlim=(0, 1.035), ylim=(-0.05, 1.08),
           xlabel=r"Hamiltonian parameter $\eta$", ylabel=r"$p(\eta)$")
    ax.legend(loc="upper left")


def panel_two_state_works(ax):
    g = np.linspace(-8, 4, 481)
    ax.axvline(0, color="0.6", ls=":", lw=STYLE["lw_thin"], zorder=0)
    # Here line style distinguishes work direction. Colour and shape encode depth.
    directions = [("Reverse", "-", True), ("Forward", LS["B"], False)]
    for dep, (delta, g1) in TWO_STATE.items():
        lines = works(g, delta)[1:]
        points = works(g1, delta)[1:]
        for (_, ls, filled), y, y1 in zip(directions, lines, points):
            ax.plot(g, y, color=C[dep], ls=ls)
            ax.plot(g1, y1, marker=M[dep], color=C[dep], ls="none",
                    ms=STYLE["ms_big"], mfc=C[dep] if filled else "white", zorder=4)
    key = [Line2D([], [], color="0.22", ls=ls, label=s)
           for s, ls, _ in directions]
    ax.legend(handles=key, loc="upper right")
    ax.set(xlim=(-8, 4), ylim=(-0.055, 1.36),
           xlabel=r"$G_1/(k_BT)$", ylabel="Exchange work (eV)")


# Figure 5 tests the transferable contrast. Panel a uses the archived forecast
# and the endpoint-only alternative. Panel b pairs blind and observed work in
# each held-out group on the shared four-state window (SI, Section X).
# Same Okabe-Ito family as B (#0072B2) and I (#D55E00).
MID_COLOUR = "#009E73"


def panel_mid_population(ax):
    fit = pd.read_csv(MID / "prediction.csv")
    pred = pd.read_csv(MID / "mid4_forecast.csv", index_col=0).forecast
    delta = pred.loc["contrast_eV"]
    grid = np.linspace(.875, 1, 301)
    def profile(g):
        return 1 / (1 + np.exp(g + BETA * delta * (1 - grid)))
    ax.plot(grid, profile(pred.loc["G1/kBT"]), color="0.40", ls="--",
            lw=1.8, label="Depth interpolation")
    endpoint = pd.read_csv(MID / "crossval.csv").p1_train.values
    curves = np.array([profile(np.log((1-p)/p)) for p in endpoint])
    ax.plot(grid, curves.mean(axis=0), lw=2, color=MID_COLOUR, label="Local population")
    y = fit.observed.values
    ax.errorbar(fit.eta.values, y, yerr=[y-fit.lower.values, fit.upper.values-y],
                color=MID_COLOUR, fmt="o", ls="none", mfc="white", mec=MID_COLOUR,
                mew=1, capsize=2, lw=1.1, ms=4.8, zorder=5, label="Simulation")
    ax.set(xlim=(.869, 1.006), ylim=(-.035, .84), ylabel=r"Separated fraction $p(\eta)$",
           xlabel=r"Hamiltonian parameter $\eta$")
    ax.set_xticks([.875, .90, .925, .95, .975, 1])
    ax.legend(loc="upper left", handlelength=1.6)


def panel_mid_work(ax):
    data = pd.read_csv(MID / "holdout.csv").set_index("region")
    boot = pd.read_csv(MID / "holdout_sensitivity.csv", index_col=0)
    obs = boot.loc[["testR"]].set_index("region")
    for j,(z,colour) in enumerate([("B",C["B"]), ("M",MID_COLOUR), ("I",C["I"])]):
        row = data.loc[z]
        x = [j-.11,j+.11]
        ax.plot(x, [row.logitR,row.testR], color=colour, lw=1.25)
        ax.plot(x[0], row.logitR, marker="s",ms=5, mec=colour, mfc="white", mew=1)
        ax.errorbar(x[1], row.testR, yerr=[[row.testR-obs.loc[z,"lo"]],[obs.loc[z,"hi"]-row.testR]],
                    color=colour, fmt="o", capsize=2, lw=1.1, ms=5)
    ax.set_xticks([0,1,2], ["Interior", "4 Å", "Interface"])
    ax.set(xlim=(-.5,2.5), ylim=(-.012,.325), xlabel="Defect environment",
           ylabel=r"Reverse exchange work (eV)")
    ax.legend(handles=[Line2D([],[],marker=m,ms=5,ls="none",mfc=fc,color=".2",label=l)
                       for m,fc,l in [("s","white","From populations"),("o",".2","From gaps")]],
              loc="upper left",handlelength=1)


def panel_state_energy(ax):
    """State-resolved origin of the fixed-geometry gap shift."""
    s = state_decomp().sort_values("alpha")
    ax.axhline(0, color="0.65", lw=STYLE["lw_thin"], zorder=1)
    spec = (("dc0", r"reactant $R$", "0.15", "o", "-"),
            ("dc1", r"product $T$", "0.55", "s", (0, (4.0, 2.2))),
            ("deps", r"gap $T-R$", C["I"], "^", (0, (1.2, 1.6))))
    for col, lab, colr, mk, ls in spec:
        y = s[col].to_numpy(float)
        lo = s.get(f"{col}_lo")
        hi = s.get(f"{col}_hi")
        if lo is not None:
            err = np.vstack([y - lo.to_numpy(float), hi.to_numpy(float) - y])
        else:
            err = None
        ax.errorbar(s.alpha, y, yerr=err, color=colr, ls=ls, marker=mk,
                    ms=STYLE["ms"], lw=STYLE["lw"], capsize=1.8,
                    elinewidth=STYLE["lw_thin"], label=lab, zorder=3)
    # the table only resolves the product-side window; a 0-1 axis would be
    # nine tenths empty
    ax.set_xlim(float(s.alpha.min()) - 0.008, float(s.alpha.max()) + 0.008)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"$\Delta E$ at matched $(d,r_g)$ (eV)")
    ax.margins(y=0.14)
    ax.legend(loc="upper left", handlelength=2.0)


def chi_cases() -> pd.DataFrame:
    f = finite_field()
    return f[f.usable.astype(str).str.lower() == "true"]


@lru_cache(maxsize=None)
def singlet_gap() -> pd.DataFrame:
    """One row per configuration: singlet excitation, triplet gap, separation."""
    # The inclusion flag combines distance selection with the frame audit.
    df = pd.read_csv(MID / "singlet_pairs.csv")
    return df[df.included].copy()


def _picture_inset(ax, path, xy, height, color="0.6"):
    """Place a snapshot in an otherwise empty part of a panel.

    xy is the lower-left corner in axes fraction and height the height as a
    fraction of the axes; the width follows the picture's own aspect ratio, so
    the render is not stretched to fill a box of the wrong shape. The hairline
    frame marks the edge of the snapshot, which is white like the axes.
    """
    img = plt.imread(path)
    box = ax.get_position()
    fw, fh = ax.figure.get_size_inches()
    w_in, h_in = box.width * fw, box.height * fh
    w = height * h_in * (img.shape[1] / img.shape[0]) / w_in
    ins = ax.inset_axes([xy[0], xy[1], w, height])
    ins.imshow(img, interpolation="lanczos", aspect="auto")
    ins.set_xticks([])
    ins.set_yticks([])
    for s in ins.spines.values():
        s.set_linewidth(STYLE["lw_thin"])
        s.set_color(color)
    ins.set_label("<picture>")
    return ins


def panel_chi(ax, inset=False):
    """Frozen-nuclei field coupling along the charge-separation axis.

    The standalone archive version is drawn without the inset; the published
    two-panel figure carries it, because only there is the panel wide enough to
    keep the picture off the points.
    """
    q = chi_cases()
    xx = np.linspace(2.0, 10.2, 60)
    h = []
    for dep in DEPTHS:
        d = q[q.depth == dep]
        k, c = np.polyfit(d.oh_e, d.s, 1)
        ax.plot(d.oh_e, d.s, ls="", marker=M[dep], ms=STYLE["ms"], color=C[dep],
                mfc="white", mew=0.9, zorder=3)
        ax.plot(xx, k * xx + c, color=C[dep], ls=LS[dep], lw=STYLE["lw"], zorder=2)
        pred = k * d.oh_e + c
        r2 = 1.0 - ((d.s - pred) ** 2).sum() / ((d.s - d.s.mean()) ** 2).sum()
        h.append(Line2D([], [], color=C[dep], ls=LS[dep], marker=M[dep],
                        ms=STYLE["ms"], lw=STYLE["lw"], mfc="white", mew=0.9,
                        label=rf"{LBL[dep]}: $m=" + "{:.2f}".format(k)
                        + r"\,e$  ($R^2$ = " + "{:.2f}".format(r2) + ")"))
    ax.set_xlim(1.6, 10.6)
    ax.set_xlabel(r"$d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$\chi_\varepsilon$ ($e\,\mathrm{\AA}$)")
    # inside the frame, in the empty lower-left corner: the fitted lines fall
    # from upper left to lower right, so nothing is drawn there. A legend below
    # the axes leaves the canvas and floats under the x label.
    ax.legend(handles=h, loc="lower left", handlelength=1.2, handletextpad=0.4,
              borderaxespad=0.5)
    if inset:
        # the object chi measures, in the one corner the points leave free: the
        # highest point right of d = 6 A sits at 0.45 of the axis height
        _picture_inset(ax, SPINDENSITY, (0.555, 0.560), 0.400)


def panel_eps_given_d(ax):
    """Conditional gap mean with a common-window fit.

    Each environment is shown over the range it populates (B, 2-7 A;
    I, 4-10 A) as 1 A bin means with their standard errors. The lines are
    least-squares fits to the frames of each environment over the common
    window 2 <= d <= 9 A, so that the two slopes are directly comparable;
    the legend prints those slopes.
    """
    d = frames()
    g = d[np.abs(d.alpha_grid - 1.0) < 1e-7]
    bins = np.arange(0, 12.5, 1.0)
    xx = np.linspace(2.0, 9.0, 40)
    h = []
    for dep in DEPTHS:
        s = g[g.depth == dep]
        idx = np.digitize(s.oh_e_distance_A, bins) - 1
        lo, hi = DISPLAY_D[dep]
        ctr, mu, se = [], [], []
        for k in range(len(bins) - 1):
            m = idx == k
            c = 0.5 * (bins[k] + bins[k + 1])
            if m.sum() < 8 or c < lo or c > hi:
                continue
            v = s.eps[m]
            ctr.append(c)
            mu.append(v.mean())
            se.append(v.std(ddof=1) / np.sqrt(len(v)))
        ax.errorbar(ctr, mu, yerr=se, ls="", marker=M[dep], ms=STYLE["ms"],
                    color=C[dep], mfc="white", mew=0.9, capsize=0,
                    elinewidth=STYLE["lw_thin"], zorder=3)
        w = (s.oh_e_distance_A >= 2.0) & (s.oh_e_distance_A <= 9.0)
        k, c0 = np.polyfit(s.oh_e_distance_A[w], s.eps[w], 1)
        ax.plot(xx, k * xx + c0, color=C[dep], ls=LS[dep], lw=STYLE["lw"],
                zorder=2)
        resid = np.asarray(mu) - (k * np.asarray(ctr) + c0)
        r2 = 1.0 - (resid ** 2).sum() / ((np.asarray(mu) - np.mean(mu)) ** 2).sum()
        h.append(Line2D([], [], color=C[dep], ls=LS[dep], lw=STYLE["lw"],
                        marker=M[dep], ms=STYLE["ms"], mfc="white", mew=0.9,
                        label=rf"{LBL[dep]}: $m={k:.2f}$  ($R^2$ = {r2:.2f})"))
    ax.set_xlim(1.5, 10.6)
    ax.set_xlabel(r"$d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$\langle\varepsilon\mid d\rangle$ (eV)")
    ax.legend(handles=h, loc="lower left")

# --------------------------------------------------------------------------
# SI panels
# --------------------------------------------------------------------------
def _validation_panel(ax, xcol, ycol, xlabel, ylabel, unit=r"$\mathrm{\AA}$"):
    v = density_validation()
    for dep in DEPTHS:
        g = v[v.depth == dep]
        r2d = 1.0 - ((g[ycol] - g[xcol]) ** 2).sum() / ((g[xcol] - g[xcol].mean()) ** 2).sum()
        ax.scatter(g[xcol], g[ycol], s=13, marker=M[dep], color=C[dep],
                   alpha=0.85, edgecolors="none", zorder=3,
                   label=rf"{LBL[dep]} ($R^2$ = " + "{:.3f}".format(r2d) + ")")
    lo = float(min(v[xcol].min(), v[ycol].min()))
    hi = float(max(v[xcol].max(), v[ycol].max()))
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.45", lw=STYLE["lw_thin"], ls="--", zorder=1)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right")


def panel_density_d(ax):
    _validation_panel(ax, "d_dft_A", "d_model_A",
                      r"DFT $d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)",
                      r"density-model $d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")


def _mean_se(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def panel_rg_mean(ax):
    """Mean gyration radius along the interpolation, model against DFT.

    Each point is the mean over the screened configurations at one state in one
    environment. Point by point the residual of the model is as large as the
    spread of r_g inside a state, so the diagonal comparison has little to
    resolve; the state means carry the comparison.
    """
    d = density_validation()
    h = []
    for dep in DEPTHS:
        g = d[d.depth == dep]
        rows = sorted((float(a),) + _mean_se(s.rg_model_A) + _mean_se(s.rg_dft_A)
                      for a, s in g.groupby("alpha"))
        a = np.array([r[0] for r in rows])
        ax.errorbar(a, [r[1] for r in rows], yerr=[r[2] for r in rows], color=C[dep],
                    ls="-", marker=M[dep], ms=STYLE["ms"], mfc=C[dep], mew=0.9,
                    lw=STYLE["lw"], elinewidth=STYLE["lw_thin"], capsize=1.6, zorder=3)
        ax.errorbar(a, [r[3] for r in rows], yerr=[r[4] for r in rows], color=C[dep],
                    ls="--", marker=M[dep], ms=STYLE["ms"], mfc="white", mew=0.9,
                    lw=STYLE["lw_thin"], elinewidth=STYLE["lw_thin"], capsize=1.6, zorder=2)
        h.append(Line2D([], [], color=C[dep], ls="-", marker=M[dep], ms=STYLE["ms"],
                        mfc=C[dep], mew=0.9, lw=STYLE["lw"], label=rf"{LBL[dep]}, model"))
        h.append(Line2D([], [], color=C[dep], ls="--", marker=M[dep], ms=STYLE["ms"],
                        mfc="white", mew=0.9, lw=STYLE["lw_thin"], label=rf"{LBL[dep]}, DFT"))
    ax.set_xlim(0.898, 1.006)
    ax.set_ylim(2.15, 2.84)
    ax.set_xticks([0.90625, 0.9375, 0.96875, 0.984375, 1.0])
    ax.set_xticklabels(["0.906", "0.938", "0.969", "0.984", "1"])
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"$\langle r_g\rangle$ ($\mathrm{\AA}$)")
    ax.legend(handles=h, loc="upper left", ncol=2, columnspacing=1.0, handlelength=2.2)


# --------------------------------------------------------------------------
# Figure S9: DFT spin density and model rho_e / rho_OH isosurfaces
# --------------------------------------------------------------------------
def density_model_figure(path: Path):
    """Reuse the isosurface renderings corresponding to the archived cube grids."""
    crops = [DATA / "density_validation/S9" / (tag + "_square.png")
             for tag in ("dft_spin", "model_rho_e", "model_rho_oh")]
    fig = plt.figure(figsize=(7.1, 2.85))
    axes = [fig.add_axes([0.005 + i * 0.332, 0.01, 0.325, 0.87]) for i in range(3)]
    titles = ["DFT spin density", r"Model $\rho_e$", r"Model $\rho_{\mathrm{OH}}$"]
    for ax, png, s, title in zip(axes, crops, "abc", titles):
        ax.imshow(plt.imread(png))
        ax.set_axis_off()
        ax.set_label("<image>")
        ax.text(-0.02, 1.0, s, transform=ax.transAxes, fontsize=STYLE["panel_letter"],
                fontweight="bold", va="bottom", ha="left")
        ax.text(0.5, 1.02, title, transform=ax.transAxes, fontsize=STYLE["fs_base"],
                va="bottom", ha="center")
    save(fig, path, panel_axes=axes, panel_ids=["a", "b", "c"],
         row_groups=[["a", "b", "c"]], require_panel_labels=False)


def panel_singlet_gap(ax):
    """Lowest singlet excitation against the triplet gap at identical nuclei.

    Both energies are PBEh(0.40)-rVV10 on the same configuration, so the panel
    compares two reference calculations and contains no potential. Only the
    charge-transfer branch is drawn: configurations with d < 9 A, where the
    closed-shell anion still binds the excitation.
    """
    d = singlet_gap()
    near = d[d.d < 9.0]
    k, c = np.polyfit(near.eps_dft, near.S1, 1)
    r = float(np.corrcoef(near.eps_dft, near.S1)[0, 1])
    off = (near.S1 - near.eps_dft).to_numpy(float)
    x0, x1 = -0.10, 2.95
    ax.plot([x0, x1], [x0, x1], color="0.55", lw=STYLE["lw_thin"],
            ls=(0, (0.6, 2.2)), zorder=1)
    xf = np.linspace(float(near.eps_dft.min()), float(near.eps_dft.max()), 20)
    ax.plot(xf, k * xf + c, color="0.15", lw=STYLE["lw"], zorder=2)
    h = []
    for dep in DEPTHS:
        g = near[near.depth == "d" + dep]
        ax.plot(g.eps_dft, g.S1, ls="", marker=M[dep], ms=STYLE["ms"], color=C[dep],
                mfc="white", mew=0.9, zorder=3)
        h.append(Line2D([], [], color=C[dep], ls="", marker=M[dep], ms=STYLE["ms"],
                        mfc="white", mew=0.9, label=LBL[dep]))
    h.append(Line2D([], [], color="0.15", lw=STYLE["lw"], label="least-squares fit"))
    ax.set_xlim(x0, x1)
    ax.set_ylim(-0.05, 3.80)
    ax.set_xlabel(r"triplet gap $\varepsilon_{\mathrm{DFT}}$ (eV)")
    ax.set_ylabel(r"lowest singlet excitation $S_1$ (eV)")
    ax.legend(handles=h, loc="upper left", handlelength=1.8)
    ax.annotate("slope " + f"{k:.3f}" + "\n" + f"$r={r:.3f}$" + "\n"
                + rf"mean difference $+{off.mean():.3f}\pm{off.std(ddof=1)/np.sqrt(len(off)):.3f}$ eV",
                xy=(0.51, 0.20), xycoords="axes fraction", va="top",
                fontsize=STYLE["fs_ann"], linespacing=1.35)




def panel_balance(ax):
    """Compact--separated free energy on the product side, no extrapolation.

    The curve is Delta G_CS = -kT ln[p/(1-p)] at the 6 A dividing surface,
    evaluated by MBAR on a 1001-point eta grid over 0.875 <= eta <= 1
    (20261105_crossover_sumrule_v1, d-bearing pool). Its slope is the gap
    contrast Delta eps_CS by the exact path relation, so the curve is drawn only
    where it is sampled. Markers are the sampled states with 95% intervals from
    the 60-replicate PMF bootstrap. The interfacial zero is the eta at p = 1/2.
    """
    ax.axhline(0.0, color="0.55", lw=STYLE["lw_thin"], ls=(0, (0.6, 2.2)), zorder=1)
    h = []
    for dep in DEPTHS:
        w = pd.read_csv(SUMRULE / f"dense_window_{dep}.csv")
        dG = -KT * np.log(w.p / (1 - w.p))
        ax.plot(w.eta, dG, color=C[dep], ls=LS[dep], lw=STYLE["lw"], zorder=2)
        t = pmf_twostate(dep).sort_values("alpha")
        s = t[t.alpha >= 0.875 - 1e-9]
        b = pmf_boot(dep)
        lo, hi = [], []
        for a in s.alpha:
            v = b[np.abs(b.alpha - a) < 1e-9].dG6.dropna().to_numpy()
            lo.append(np.percentile(v, 2.5))
            hi.append(np.percentile(v, 97.5))
        yerr = np.vstack([s.dG6 - np.asarray(lo), np.asarray(hi) - s.dG6])
        ax.errorbar(s.alpha, s.dG6, yerr=yerr, ls="", marker=M[dep], ms=STYLE["ms"],
                    color=C[dep], mfc="white", mew=0.9, elinewidth=STYLE["lw_thin"],
                    capsize=0, zorder=3)
        crossing = np.flatnonzero(np.diff(np.sign(dG)) != 0)
        if len(crossing):
            i = crossing[0]
            star = float(w.eta[i] - dG[i] * (w.eta[i + 1] - w.eta[i]) / (dG[i + 1] - dG[i]))
            lab = rf"{LBL[dep]}: $\eta^*={star:.3f}$"
            ax.plot([star], [0.0], marker="x", color=C[dep], ms=STYLE["ms"], zorder=4)
        else:
            lab = rf"{LBL[dep]}: no crossing for $\eta\leq1$"
        h.append(Line2D([], [], color=C[dep], ls=LS[dep], marker=M[dep],
                        ms=STYLE["ms"], mfc="white", mew=0.9, lw=STYLE["lw"], label=lab))
    ax.set_xlim(0.868, 1.007)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"$\Delta G_{CS}$ (eV)")
    ax.legend(handles=h, loc="lower left", handlelength=2.6)


def panel_field(ax):
    """SI: definition of the difference-dipole slope, not a data plot.

    The vertical gap is linear in the applied field through the symmetric point,
    so the schematic is a straight line of slope -chi_g; the measured slopes are
    -0.584 and -0.551 e (SM). Nothing here is fabricated data: the line is drawn
    with unit slope in arbitrary field units and the slope is what the panel
    defines.
    """
    x = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.plot(x, -x, "-", color="0.15", lw=STYLE["lw"])
    ax.plot(x, -x, "o", color="0.15", ms=STYLE["ms_big"])
    ax.set_xticks(x)
    ax.set_xticklabels([r"$-h$", r"$-h/2$", r"$0$", r"$h/2$", r"$h$"])
    ax.set_xlabel("external field")
    ax.set_ylabel(r"$\varepsilon$")
    ax.set_yticks([])


KT = 1.0 / BETA            # eV per reduced energy unit, 330 K

# lambda bars: heights from lambda_full.csv, intervals from bootstrap_full.csv,
# both written by the same 2026-10-30 run and the same 200 replicates.


def _recentre(y, y0, lo0, hi0):
    """Move the interval of an earlier resampling onto a new set of points."""
    return y - (y0 - lo0), y + (hi0 - y0)


def _interval_panel(ax, col, ylabel):
    """Point ladder with the resampled 95% interval of the same archive."""
    t, e = thermo(), alpha_errors()
    for dep in DEPTHS:
        g = t[t.depth == dep].sort_values("alpha").copy()
        r = e[e.depth == dep].sort_values("alpha").copy()
        g["key"], r["key"] = g.alpha.round(4), r.alpha.round(4)
        m = g.merge(r[["key", f"{col}_lo", f"{col}_hi", col]], on="key",
                    how="left", suffixes=("", "_old"))
        y = m[col].to_numpy(float)
        ok = np.isfinite(m[f"{col}_old"].to_numpy(float))
        curve(ax, m.alpha, y, dep)
        if ok.any():
            lo, hi = _recentre(y[ok], m[col + "_old"].to_numpy(float)[ok],
                               m[f"{col}_lo"].to_numpy(float)[ok],
                               m[f"{col}_hi"].to_numpy(float)[ok])
            ax.errorbar(m.alpha[ok], y[ok], yerr=np.vstack([y[ok] - lo, hi - y[ok]]),
                        color=C[dep], ls="none", marker=M[dep], ms=STYLE["ms"],
                        capsize=1.8, elinewidth=STYLE["lw_thin"], zorder=3)
    ax.set_xlim(-0.045, 1.045)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(ylabel)
    env_legend(ax, loc="best")


def panel_mean_interval(ax):
    """Mean gap along the interpolation with its 95% interval."""
    _interval_panel(ax, "mean", r"$\langle\varepsilon\rangle_\eta$ (eV)")


def panel_variance_interval(ax):
    """Gap variance along the interpolation with its 95% interval."""
    _interval_panel(ax, "var", r"gap variance $V_\eta$ (eV$^2$)")


def panel_free_energy(ax):
    """Free energy along the interpolation from the full MBAR weights."""
    end = {}
    for dep in DEPTHS:
        g = dense_path().query("depth == @dep")
        a = g.alpha.to_numpy(float)
        f = g.f.to_numpy(float)
        F = (f - f[0]) / BETA
        # 513-point path: mark only the ten sampled states, otherwise the
        # markers overlap into a stroke
        sampled, _ = series(dep, "mean")
        at = [int(np.argmin(np.abs(a - s))) for s in sampled]
        curve(ax, a, F, dep, markevery=at)
        end[dep] = float(F[-1])
        ax.plot([1.0], [F[-1]], marker=M[dep], ms=STYLE["ms"],
                color=C[dep], ls="none", zorder=4)
    ax.axhline(0, color="0.7", lw=STYLE["lw_thin"], zorder=0)
    ax.annotate(r"$\Delta F(1)=" + f"{end['I'] - end['B']:+.3f}" + "$ eV",
                xy=(0.97, 0.07), xycoords="axes fraction", ha="right",
                fontsize=STYLE["fs_ann"])
    ax.set_xlim(-0.045, 1.045)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"$F(\eta)-F(0)$ (eV)")
    env_legend(ax, loc="upper left")


def panel_lambda(ax):
    """The two directional works at the endpoints, with resampled intervals."""
    lam = lambda_table()
    b = bootstrap()
    w = 0.38
    for i, q in enumerate(("lam_F_mean", "lam_R_mean")):
        for j, dep in enumerate(DEPTHS):
            r = lam[lam.depth == dep].iloc[0]
            y = float(r[q])
            ci = b[(b.depth == dep) & (b.quantity == q)].iloc[0]
            lo, hi = float(ci.lo), float(ci.hi)
            x = i + (j - 0.5) * w
            ax.bar(x, y, width=w * 0.88, color=C[dep], alpha=1.0 if dep == "I" else 0.55,
                   lw=0, zorder=2)
            ax.errorbar(x, y, yerr=np.array([[y - lo], [hi - y]]), color="0.15",
                        lw=STYLE["lw_thin"], capsize=2.5, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"$\lambda_F$", r"$\lambda_R$"])
    ax.set_xlabel("work direction")
    ax.set_ylabel(r"reorganization work (eV)")
    ax.set_ylim(0, None)
    ax.set_xlim(-0.55, 1.55)
    h = [Patch(facecolor=C[d], alpha=1.0 if d == "I" else 0.55, lw=0, label=LBL[d])
         for d in DEPTHS]
    ax.legend(handles=h, loc="upper left", handlelength=1.2)


def _gap_spectrum(ax, dep):
    """p(eps) at every state of the interpolation, one environment."""
    d = gap_frames()
    al = np.sort(d.alpha_grid.unique().astype(float))
    bins = np.linspace(-3.0, 7.2, 72)
    ctr = 0.5 * (bins[1:] + bins[:-1])
    cmap = plt.get_cmap("viridis")
    norm = mpl.colors.Normalize(float(al.min()), float(al.max()))
    for a in al:
        v = d[(np.abs(d.alpha_grid - a) < 1e-6) & (d.depth == dep)].eps
        h, _ = np.histogram(v, bins=bins, density=True)
        ax.plot(ctr, h, color=cmap(norm(a)), lw=STYLE["lw"] if a == 1.0 else STYLE["lw_thin"],
                solid_capstyle="round")
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = ax.figure.colorbar(sm, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(r"$\eta$", fontsize=STYLE["fs_legend"])
    cb.ax.tick_params(labelsize=STYLE["fs_tick"])
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, None)
    ax.set_xlabel(r"vertical gap $\varepsilon$ (eV)")
    ax.set_ylabel(r"$p(\varepsilon)$ (eV$^{-1}$)")


def panel_gap_bulk(ax):
    _gap_spectrum(ax, "B")


def panel_gap_interface(ax):
    _gap_spectrum(ax, "I")


def _k3(dep):
    """Third cumulant from the 2026-10-30 full-MBAR point estimates."""
    a, k = series(dep, "kappa3")
    return a, k


def panel_spectrum(ax):
    """Variance spectrum along the interpolation, with its centroid."""
    for dep in DEPTHS:
        g = dense_path().query("depth == @dep")
        a, V = g.alpha.to_numpy(float), g["var"].to_numpy(float)
        norm = trapezoid(V, a)
        ax.plot(a, V / norm, color=C[dep], ls=LS[dep], lw=STYLE["lw"])
        ax.axvline(trapezoid(a * V, a) / norm, color=C[dep],
                   lw=STYLE["lw_thin"], ls=":")
    ax.set_xlim(-0.045, 1.045)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"$V_\eta/\int V\,d\eta$")
    h = [Line2D([], [], color=C[d], ls=LS[d], marker=M[d], ms=STYLE["ms"],
                lw=STYLE["lw"], label=LBL[d]) for d in DEPTHS]
    h.append(Line2D([], [], color="0.45", ls=":", lw=STYLE["lw_thin"],
                    label=r"$\bar\eta_V$"))
    ax.legend(handles=h, loc="upper left")


def panel_kappa3(ax):
    """Third cumulant of the gap along the interpolation."""
    for dep in DEPTHS:
        a, k = _k3(dep)
        curve(ax, a, k, dep)
    ax.axhline(0, color="0.6", lw=STYLE["lw_thin"])
    ax.set_xlim(-0.045, 1.045)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"$\kappa_3$ (eV$^3$)")
    ax.margins(y=0.12)
    env_legend(ax, loc="lower left")


# --------------------------------------------------------------------------
# potential validation: parity of the two MACELES potentials on frozen eval sets
# --------------------------------------------------------------------------
# the panel label names the data set only; which potential and which state are
# carried by the caption, and the INI/FIN checkpoint tags are not used here
PARITY_LABEL = {("train", "ini"): "training set", ("train", "fin"): "training set",
                ("dft", "ini"): "validation set", ("dft", "fin"): "validation set"}


@lru_cache(maxsize=None)
def parity(kind, state):
    folder = DATA / "potential_parity"
    dataset = "train" if kind == "train" else "validation"
    table = pd.read_csv(folder / "parity_stats.csv")
    row = table[(table.dataset == dataset) & (table.potential == state)].iloc[0]
    energy = pd.read_csv(folder / row.state / f"parity_frames_{dataset}.csv")
    force = pd.read_csv(folder / row.state / f"parity_forces_sample_{dataset}.csv")
    assert len(energy) == row.n_frames
    def values(prefix, unit):
        return {metric: row[f"{prefix}_{metric}_mev_per_{unit}"] / 1000
                for metric in ("rmse", "mae", "bias")}
    return dict(e_ref=energy.e_ref_ev_per_atom.values, e_pred=energy.e_pred_ev_per_atom.values,
                f_ref=force.f_ref_ev_per_A.values, f_pred=force.f_pred_ev_per_A.values,
                energy=values("e","atom"), force=values("f","A"))


def parity_data(kind, state, quantity):
    """Arrays, labels and statistics of one evaluation; read once, used twice."""
    p = parity(kind, state)
    if quantity == "energy":
        x, y, st = p["e_ref"], p["e_pred"], p["energy"]
        return dict(x=x, y=y, st=st, unit="meV/atom", scale=1e3, size=7.0, alpha=0.45,
                    xlabel="DFT energy (eV/atom)", ylabel="MACE energy (eV/atom)",
                    core=None)
    x, y, st = p["f_ref"], p["f_pred"], p["force"]
    # a few components reach 100 eV/A and would shrink the rest into a line
    core = np.percentile(np.concatenate([x, y]), [0.1, 99.9])
    return dict(x=x, y=y, st=st, unit=r"meV/$\mathrm{\AA}$", scale=1e3, size=1.6,
                alpha=0.25, xlabel=r"DFT force (eV/$\mathrm{\AA}$)",
                ylabel=r"MACE force (eV/$\mathrm{\AA}$)", core=core)


def _parity_core(d):
    x, y = d["x"], d["y"]
    if d["core"] is not None:
        return d["core"]
    lo = float(min(np.min(x), np.min(y)))
    hi = float(max(np.max(x), np.max(y)))
    pad = 0.04 * (hi - lo) if hi > lo else 1.0
    return np.array([lo - pad, hi + pad])


def _parity_frame(ax):
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.xaxis.set_major_locator(MaxNLocator(5, prune="both"))
    ax.yaxis.set_major_locator(MaxNLocator(5, prune="both"))


def _parity_stats(ax, kind, state, d, top=True):
    st, scale, unit = d["st"], d["scale"], d["unit"]
    y0 = 0.885 if top else 0.96
    ax.annotate(PARITY_LABEL[(kind, state)], xy=(0.04, y0),
                xycoords="axes fraction", va="top", fontsize=STYLE["fs_ann"])
    ax.annotate("RMSE " + f"{st['rmse'] * scale:.2f}" + " " + unit,
                xy=(0.04, y0 - 0.11), xycoords="axes fraction", va="top",
                fontsize=STYLE["fs_ann"])
    ax.annotate("MAE " + f"{st['mae'] * scale:.2f}" + " " + unit,
                xy=(0.04, y0 - 0.22), xycoords="axes fraction", va="top",
                fontsize=STYLE["fs_ann"])


def panel_parity(kind, state, quantity):
    """One parity panel: reference against potential, identity line, error line."""
    def draw(ax):
        d = parity_data(kind, state, quantity)
        x, y = d["x"], d["y"]
        core = _parity_core(d)
        # an alpha-rasterized scatter written to PDF gets an inverted soft mask
        # and disappears; rasterizing the whole layer keeps the image opaque
        ax.set_rasterization_zorder(2.5)
        ax.scatter(x, y, s=d["size"], color="0.15", alpha=d["alpha"],
                   edgecolors="none", rasterized=True, zorder=2)
        # under the points and dotted: at these error levels the cloud is a thin
        # band on the identity, and an opaque line above it would hide the data
        ax.plot(core, core, color="0.55", lw=STYLE["lw_thin"], ls=(0, (0.6, 2.2)), zorder=1)
        ax.set_xlim(core[0], core[1])
        ax.set_ylim(core[0], core[1])
        _parity_frame(ax)
        ax.set_xlabel(d["xlabel"])
        ax.set_ylabel(d["ylabel"])
        _parity_stats(ax, kind, state, d)
        # the cloud of a converged potential is thinner than a line, so the
        # same points are repeated below as reference minus potential
        ins = ax.inset_axes([0.60, 0.10, 0.37, 0.26])
        ins.set_label("<inset>")
        ins.set_rasterization_zorder(2.5)
        ins.scatter(x, (y - x) * d["scale"], s=0.8, color="0.15", alpha=0.30,
                    edgecolors="none", rasterized=True, zorder=2)
        ins.axhline(0.0, color="0.45", lw=STYLE["lw_thin"], zorder=1)
        for sgn in (-1.0, 1.0):
            ins.axhline(sgn * d["st"]["rmse"] * d["scale"], color="0.55", lw=STYLE["lw_thin"],
                        ls=(0, (0.8, 1.8)), zorder=1)
        ins.set_xlim(core[0], core[1])
        ins.set_ylim(-4.0 * d["st"]["rmse"] * d["scale"],
                     4.0 * d["st"]["rmse"] * d["scale"])
        ins.xaxis.set_major_locator(MaxNLocator(2, prune="both"))
        ins.yaxis.set_major_locator(MaxNLocator(2, prune="both"))
        ins.tick_params(labelsize=5.0, length=1.4, width=0.45, pad=1.0, labelbottom=False)
        ins.ticklabel_format(useOffset=False, style="plain")
    return draw



def panel_schedule(ax):
    """The protocol drawing: two states, the interpolation, and the observables.

    Drawn from a rendered raster of the vector source; it is a drawing, so it
    carries no axes and no units of its own.
    """
    ax.imshow(plt.imread(SCHEDULE), interpolation="lanczos")
    ax.set_axis_off()
    ax.set_label("<image>")

# --------------------------------------------------------------------------
# drivers
# --------------------------------------------------------------------------
def single(draw, path: Path, size=None, **adjust):
    fig, ax = plt.subplots(figsize=size or STYLE["fig_single"])
    draw(ax)
    kw = dict(left=0.105, right=0.985, bottom=0.115, top=0.975)
    kw.update(adjust)
    fig.subplots_adjust(**kw)
    save(fig, path)
    return path


def pair(draws, letters, path: Path, wspace=0.30):
    size = STYLE["fig_triple"] if len(draws) == 3 else STYLE["fig_pair"]
    fig, axes = plt.subplots(1, len(draws), figsize=size)
    # the layout is set before the panels are drawn: a panel that places an
    # inset needs its final axes box to keep the picture undistorted
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.130, top=0.945,
                        wspace=0.34 if len(draws) == 3 else wspace)
    for ax, d, s in zip(axes, draws, letters):
        d(ax)
        letter(ax, s)
    save(fig, path, panel_axes=list(axes), panel_ids=list(letters))
    return path


def image_pair(image_draw, data_draw, path: Path, width=7.1, gutter=0.68):
    """A drawing beside a data panel at equal height.

    The widths follow the drawing's own aspect ratio, so the drawing is neither
    stretched nor padded, and the data panel keeps its full height. The gutter is
    wide enough for the data panel's y label and tick labels, which sit to the
    left of its axes and would otherwise run into the drawing.
    """
    img = plt.imread(SCHEDULE)
    aspect_img = img.shape[1] / img.shape[0]
    aspect_data = 1.34
    h = (width - gutter) / (aspect_img + aspect_data)
    fig = plt.figure(figsize=(width, h))
    ax_img = fig.add_axes([0.0, 0.0, aspect_img * h / width, 1.0])
    ax_dat = fig.add_axes([(aspect_img * h + gutter) / width, 0.0,
                           aspect_data * h / width, 1.0])
    image_draw(ax_img)
    data_draw(ax_dat)
    for ax, s in ((ax_img, "a"), (ax_dat, "b")):
        ax.text(0.0, 1.015, s, transform=ax.transAxes, fontsize=STYLE["panel_letter"],
                fontweight="bold", va="bottom", ha="left")
    save(fig, path, panel_axes=[ax_img, ax_dat], panel_ids=["a", "b"],
         row_groups=[["a", "b"]])
    return path


def quad(draws, letters, path: Path):
    """2x2 composite of four panels that also exist on their own."""
    fig, axes = plt.subplots(2, 2, figsize=STYLE["fig_quad"])
    for ax, d, s in zip(axes.ravel(), draws, letters):
        d(ax)
        # above the frame, not at the default 1.045: the y tick labels of these
        # panels are wide and reach the top-left corner of the axes
        ax.text(-0.175, 1.06, s, transform=ax.transAxes, fontsize=STYLE["panel_letter"],
                fontweight="bold", va="bottom", ha="left")
    fig.subplots_adjust(left=0.100, right=0.990, bottom=0.085, top=0.945,
                        wspace=0.40, hspace=0.60)
    save(fig, path, panel_axes=list(axes.ravel()), panel_ids=list(letters))
    return path


# --------------------------------------------------------------------------
# panel registry
# --------------------------------------------------------------------------
ADJUST = {"Figure_S10": dict(right=0.865), "Figure_S11": dict(right=0.865)}
SINGLES = {
    "Figure_S3": panel_spectrum, "Figure_S4": panel_kappa3,
    "Figure_S5": panel_mean_interval, "Figure_S6": panel_free_energy,
    "Figure_S7": panel_lambda, "Figure_S10": panel_gap_bulk,
    "Figure_S11": panel_gap_interface, "Figure_S12": panel_singlet_gap,
    "Figure_S13": panel_state_energy, "Figure_S14": panel_field,
    "Figure_S15": panel_pd_states, "Figure_S17": panel_balance,
}
COMPOSITES = (
    ("image_pair", "Figure_1", [panel_schedule, panel_variance], "main", "main"),
    ("pair", "Figure_2", [panel_coordinates, panel_skewness], "main", "main"),
    ("pair", "Figure_4", [panel_eps_given_d, lambda ax: panel_chi(ax, inset=True)],
     "main", "main"),
    ("pair", "Figure_3", [panel_pd, panel_pfar], "main", "main"),
    ("pair", "Figure_S18", [panel_two_state_population, panel_two_state_works], "main", "main"),
    ("pair", "Figure_5", [panel_mid_population, panel_mid_work], "main", "main"),
    ("pair", "Figure_S16", [panel_pmf_bulk, panel_pmf_iface], "main", "si"),
    ("pair", "Figure_S8", [panel_density_d, panel_rg_mean], "main", "si"),
    ("density_model", "Figure_S9", [], "main", "si"),
    ("quad", "Figure_S1", [panel_parity("train", "ini", "energy"),
                           panel_parity("train", "fin", "energy"),
                           panel_parity("dft", "ini", "energy"),
                           panel_parity("dft", "fin", "energy")], "main", "parity"),
    ("quad", "Figure_S2", [panel_parity("train", "ini", "force"),
                           panel_parity("train", "fin", "force"),
                           panel_parity("dft", "ini", "force"),
                           panel_parity("dft", "fin", "force")], "main", "parity"),
)


PANELS = {
    "Figure_1a_overview": panel_schedule,
    "Figure_1b_variance": panel_variance,
    "Figure_2a_integrated_works": panel_coordinates,
    "Figure_2b_skewness": panel_skewness,
    "Figure_3a_separation_density": panel_pd,
    "Figure_3b_separated_population": panel_pfar,
    "Figure_4a_gap_vs_separation": panel_eps_given_d,
    "Figure_4b_field_response": panel_chi,
    "Figure_S18a_two_state_population": panel_two_state_population,
    "Figure_S18b_exchange_works": panel_two_state_works,
    "Figure_5a_population_test": panel_mid_population,
    "Figure_5b_exchange_test": panel_mid_work,
}


def main():
    global PNG
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--figures", nargs="+", metavar="NAME")
    ap.add_argument("--only", choices=["all", "main", "si"], default="all")
    ap.add_argument("--output", type=Path, default=(ROOT if IN_REPO else HERE) / "figures")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()
    PNG = args.png
    names = [f"Figure_{i}" for i in range(1, 6)] + [f"Figure_S{i}" for i in range(1, 19)]
    layouts = {name:(layout, draws) for layout,name,draws,_,_ in COMPOSITES}
    if args.list:
        print(*names, *PANELS, sep="\n")
        return
    if not DATA.is_dir():
        ap.error("Set REORG_REPO to the repository root")
    requested = args.figures or names
    unknown = set(requested) - set(names) - set(PANELS)
    if unknown:
        ap.error(f"Unknown figure names: {sorted(unknown)}")
    for name in requested:
        if args.only != "all" and (args.only == "si") != name.startswith("Figure_S"):
            continue
        dest = args.output / ("panels" if name in PANELS else "") / (name + ".pdf")
        if name in SINGLES or name in PANELS:
            single(SINGLES.get(name, PANELS.get(name)), dest, **ADJUST.get(name, {}))
        else:
            layout, draws = layouts[name]
            if layout == "image_pair":
                image_pair(*draws, dest)
            elif layout == "density_model":
                density_model_figure(dest)
            else:
                (pair if layout == "pair" else quad)(draws, list("abcd")[:len(draws)], dest)
        print(dest, flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
