#!/usr/bin/env python3
"""Regenerate every figure of the ACS manuscript and Supporting Information.

Design rules
------------
* One style block (STYLE). Every panel is drawn by a function that takes an
  existing Axes, so a panel can be written on its own or placed in a composite
  without being redrawn differently.
* Cited figures are written as figures/Figure_1 through Figure_4 and
  figures/Figure_S1 through Figure_S17, matching Manuscript.tex and
  SupportingInformation.tex. Individual panels and uncited archive figures use
  descriptive names in separate subdirectories.
* Data are read from frozen tables only, with usecols, once, and cached in a
  module dict. Nothing is recomputed per panel.
* Nothing here runs MD or DFT. The one exception is the MBAR state weighting in
  the conditional-slope panel, which is a linear solve on frozen frame tables.

Sources
-------
THERMO  20261030_thermo_boot_v1/outputs/thermo_full.csv        (mean, var, kappa3)
LAMBDA  20261030_thermo_boot_v1/outputs/{lambda,bootstrap}_full.csv (works, intervals)
GEOM    v13/revision_20261028/thermo/geometry_by_alpha.csv     (median d, IQR)
HREX    20261025_hrex_mbar_v1/outputs/{frames.csv.gz,mom_*.csv,stationarity_by_run.csv}
PERALPHA 20261025_hrex_mbar_v1/outputs/per_alpha_errors.csv    (interval widths only)
HB      20261025_hrex_mbar_v1/outputs/{hb_decomposition,donor_fes}.csv
B123    20261026_repaired_b123_kcapacity_v1/outputs/b1_variance_by_ancestor.csv
DENS    20261025_hrex_mbar_v1/figures/density_validation_source_data/matched_records.csv
FF      05_extensions/finite_field/analysis/master_52cases.csv
MLP     01.mlp-train/model/{ini,fin}/eval-{train,dft_pairs}-*.xyz (potential parity)
DESC    20261025_hrex_mbar_v1/outputs/desc_*.csv
PMF     20261031_pmf_d_v1/outputs/{pmf_grid,pmf_twostate}[[_boot]]_*.csv (p(eta,d), p(eta))
PRED    20261025_hrex_mbar_v1/t_endpoint_transfer_20261028_v1/predictions.csv
        (product-endpoint computed/predicted gaps, per descriptor basis)

Which table a panel may use
---------------------------
Thermodynamic scalars (mu, V, kappa3, F, lambda) come from the authoritative
2026-10-30 run. Structural and donor quantities (d, r_g, p(eps), p(d), donor
strength, descriptor diagonals) come from the HREX archive, because no 10-30
table carries them. Mixing the two inside one number is a defect, so each panel
draws from exactly one of the two families.

The two interval ladders are the one place where the two meet: the points are
the 10-30 values and the bar widths are the 2026-10-25 resampling, because the
10-30 bootstrap table holds only the integrated scalars, not the per-alpha
ladder. An interval that is not in a table is never invented.

Figure groups
-------------
main      the eight panels and four composites cited as Figs. 1-4
geometry  uncited mean-gap and geometry diagnostics
si        cited SI geometry, field, and population panels
thermo    cited SI thermodynamic figures and an uncited variance interval panel
dist      cited SI gap distributions for the two environments
decomp    uncited donor-variance and donor-population diagnostics
diag      uncited descriptor diagonals, variance diagonals, and bias heatmap
transfer  uncited fixed-nuclei coupling and conditional-slope diagnostics
parity    eight archived panels plus Figs. S1 and S2

The parity panels stream the frozen eval extxyz archives, which is the one place
where the script reads more than a table: 1.4 GB in total, about a minute.

Usage
-----
    python3 make_figures.py                  # everything
    python3 make_figures.py --only main      # main-text figure set
    python3 make_figures.py --only si        # SI figure set in the si group
    python3 make_figures.py --only archive   # every restored archive group
    python3 make_figures.py --list           # list panels and exit
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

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

for _audit_scripts in (Path.home() / ".codex/skills/nature-figure/scripts",
                       Path.home() / ".agents/skills/nature-figure/scripts"):
    if _audit_scripts.is_dir() and str(_audit_scripts) not in sys.path:
        sys.path.insert(0, str(_audit_scripts))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

RUN = Path("/public/home/yyang/workspace/hydrated-electron/04.mlmd/"
           "03.finite-reorganization/04_models/transfer_validation/runs")
THERMO_CSV = RUN / "20261030_thermo_boot_v1/outputs/thermo_full.csv"
LAMBDA_CSV = RUN / "20261030_thermo_boot_v1/outputs/lambda_full.csv"
BOOT_CSV = RUN / "20261030_thermo_boot_v1/outputs/bootstrap_full.csv"
DENSE_PATH_CSV = RUN / "20261030_thermo_boot_v1/outputs/dense_path_full.csv"
GEOMETRY_SOURCE = HERE.parent / "v13/revision_20261028/thermo"
GEOM_CSV = GEOMETRY_SOURCE / "geometry_by_alpha.csv"
ENDPOINT_HIST = GEOMETRY_SOURCE / "endpoint_distance_hist.csv"
HREX = RUN / "20261025_hrex_mbar_v1/outputs"
FRAMES = HREX / "frames.csv.gz"
STATION = HREX / "stationarity_by_run.csv"
ALPHA_ERR = HREX / "per_alpha_errors.csv"
HB_CSV = HREX / "hb_decomposition.csv"
DONOR_CSV = HREX / "donor_fes.csv"
B123 = RUN / "20261026_repaired_b123_kcapacity_v1/outputs/b1_variance_by_ancestor.csv"
DENS = RUN / "20261025_hrex_mbar_v1/figures/density_validation_source_data/matched_records.csv"
PMF = RUN / "20261031_pmf_d_v1/outputs"
STATEDEC = RUN / "20261029_state_decomposition_v1/outputs/state_decomposition.csv"
PRED_CSV = (RUN / "20261025_hrex_mbar_v1/t_endpoint_transfer_20261028_v1"
            / "predictions.csv")
FF = Path("/public/home/yyang/workspace/hydrated-electron/04.mlmd/"
          "03.finite-reorganization/05_extensions/finite_field/"
          "analysis/master_52cases.csv")
# figures/schedule.svg rendered to an opaque raster (rsvg-convert -w 3206 -b white);
# the drawing is a raster with a few vector labels, so this loses nothing at print size
SCHEDULE = FIG / "schedule_raster.png"
# singlet TDDFT excitation against the DFT triplet gap at identical nuclei
TDDFT = Path("/public/home/yyang/workspace/hydrated-electron/04.mlmd/"
             "03.finite-reorganization/06.validation_inputs/analysis/"
             "tddft_vs_dftgap.csv")
# figures/spindensity.svg (a rendered snapshot) at 1600 px: the inset is 1.15 in
# wide, so this keeps it above 1000 dpi and costs a few hundred kB in the PDF
SPINDENSITY = FIG / "spindensity_raster.png"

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

# display range per environment in panel 3(c); the fit window is 2-9 A for both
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
def transfer_pred() -> pd.DataFrame:
    """Held-group and transferred gap predictions at the product endpoint."""
    return pd.read_csv(PRED_CSV, usecols=["depth", "model", "eps", "pred",
                                          "common_box"])


@lru_cache(maxsize=None)
def dense_path() -> pd.DataFrame:
    t = pd.read_csv(DENSE_PATH_CSV, usecols=["alpha", "depth", "f", "mean", "var", "kappa3", "ess"])
    return t.sort_values(["depth", "alpha"]).reset_index(drop=True)


@lru_cache(maxsize=None)
def geometry() -> pd.DataFrame:
    g = pd.read_csv(GEOM_CSV, usecols=["phase", "alpha", "n", "median", "q25", "q75",
                                       "mean", "lo", "hi", "far_fraction_gt6A"])
    return g.rename(columns={"phase": "depth"}).sort_values(["depth", "alpha"]).reset_index(drop=True)


@lru_cache(maxsize=None)
def endpoint_hist() -> pd.DataFrame:
    """Separation histogram at the product endpoint, frozen table."""
    return pd.read_csv(ENDPOINT_HIST, usecols=["phase", "distance_A", "density"])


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
def variance_split() -> pd.DataFrame:
    b = pd.read_csv(B123, usecols=["depth", "alpha", "ancestor", "weighting",
                                   "V_total", "V_within_d", "V_between_d"])
    return b[b.weighting == "equal_ancestor"].copy()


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
def hb_decomposition() -> pd.DataFrame:
    return pd.read_csv(HB_CSV, usecols=["depth", "alpha", "n", "p1", "mu1", "mu0",
                                        "V_within", "V_between", "V_total"])


@lru_cache(maxsize=None)
def donor_fes() -> pd.DataFrame:
    return pd.read_csv(DONOR_CSV, usecols=["depth", "alpha"] + DONOR_P)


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
def desc_pool() -> pd.DataFrame:
    """Post-cut frames with every descriptor and moment the diagonals need."""
    d = pd.concat([pd.read_csv(p) for p in sorted(HREX.glob("desc_*.csv"))],
                  ignore_index=True)
    st = pd.read_csv(STATION, usecols=["run_id", "cut_ps"])
    d = d.merge(st, on="run_id", how="left")
    d["t_abs"] = d["step"].to_numpy(float) * 5.0e-4
    d = d[d.t_abs >= d.cut_ps]
    m = pd.concat([pd.read_csv(p, usecols=["run_id", "step", "oh_e_distance_A", "rg_A",
                                           "oh_e_dz_A", "near_OH_2A_mass_fraction",
                                           "circular_resultant", "ok"])
                   for p in sorted(HREX.glob("mom_*.csv"))], ignore_index=True)
    m = m[m.ok.astype(bool)]
    d = d.merge(m.drop(columns="ok"), on=["run_id", "step"], how="inner")
    return d.reset_index(drop=True)


@lru_cache(maxsize=None)
def finite_field() -> pd.DataFrame:
    return pd.read_csv(FF, usecols=["depth", "alpha", "oh_e", "s", "usable", "seam"])


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def save(fig, path: Path, panel_axes=None, panel_ids=None, row_groups=None,
         require_panel_labels=True):
    """Write the figure as PDF and as PNG next to each other.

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
    if panel_axes is not None and len(panel_axes) > 1:
        if require_matplotlib_panel_alignment is None:
            raise RuntimeError("multi-panel export requires the panel-alignment audit helper")
        require_matplotlib_panel_alignment(
            fig,
            axes=panel_axes,
            panel_ids=panel_ids,
            row_groups=row_groups,
            json_out=path.with_suffix(".alignment.json"),
            overlay_svg=path.with_suffix(".alignment.svg"),
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=require_panel_labels,
            strict=True,
        )
    # crop to the content, as the earlier pipelines did: the explicit margins
    # above set the spacing inside the figure, not a white border around it
    tight = dict(bbox_inches="tight", pad_inches=0.05)
    fig.savefig(path, dpi=STYLE["dpi"], **tight)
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
def panel_mu(ax):
    """Mean reaction gap along the interpolation."""
    for dep in DEPTHS:
        a, mu = series(dep, "mean")
        curve(ax, a, mu, dep)
    ax.set_xlim(-0.045, 1.045)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"$\langle\varepsilon\rangle_\eta$ (eV)")
    env_legend(ax, loc="upper right")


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


def panel_separation(ax):
    """Mean OH-electron separation with its 95% interval.

    The mean, not the median, is the quantity the main text quotes (2.8 -> 8.9 A
    in the interfacial window, endpoints 4.6 and 9.8 A). The band is the interval
    from geometry_by_alpha.csv, so the panel and the text carry the same number.
    """
    g = geometry()
    g = g[g.alpha >= 0.75]
    ax.axvspan(*WINDOW, color="0.85", alpha=0.55, lw=0, zorder=0)
    for dep in DEPTHS:
        s = g[g.depth == dep].sort_values("alpha")
        ax.fill_between(s.alpha, s.lo, s.hi, color=C[dep],
                        alpha=STYLE["band_alpha"], lw=0)
        curve(ax, s.alpha, s["mean"], dep)
    ax.set_xlim(0.732, 1.022)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"mean $d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")
    env_legend(ax, loc="upper left")


# --------------------------------------------------------------------------
# geometry panels (consolidated from the v10 make_v10_figs.py 2x2)
# --------------------------------------------------------------------------
def _anc_mean(g, fn):
    return float(np.mean([fn(x) for _, x in g.groupby("ancestor", observed=True)]))


def panel_sep_vs_eta(ax):
    """Median separation with the interquartile band, on the sampled ladder.

    Only the states that the equilibrium sampling actually covers are drawn;
    the archive also contains alpha = 0 and 0.5, which belong to the reactant
    branch and would make the median jump between two modes.
    """
    g = geometry()
    g = g[g.alpha >= 0.75]
    for dep in DEPTHS:
        s = g[g.depth == dep].sort_values("alpha")
        ax.fill_between(s.alpha, s.q25, s.q75, color=C[dep],
                        alpha=STYLE["band_alpha"], lw=0)
        curve(ax, s.alpha, s["median"], dep)
    ax.axhline(6, color="0.6", lw=STYLE["lw_thin"], ls=":")
    ax.set_xlim(0.732, 1.022)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"median $d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")
    env_legend(ax, loc="upper left")


def _hist_by_ancestor(g, col, bins):
    hs = [np.histogram(x[col].to_numpy(), bins=bins, density=True)[0]
          for _, x in g.groupby("ancestor", observed=True)]
    return np.mean(hs, axis=0)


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
    vd_scripts = RUN / "20261029_kl_decomposition_tabs_v1/scripts"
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
        area = float(np.trapz(density, grid))
        if abs(area - 1.0) > 1e-8:
            raise ValueError(f"{dep}: reflected density does not normalize: {area}")
        shown = grid <= 14.0
        checks[dep] = dict(alpha=alpha, bandwidth_A=bandwidth,
                           frame_count=len(pool), weight_sum=weight_sum,
                           separated_population=population,
                           frozen_population=float(frozen.p6.iloc[0]),
                           density_integral=area,
                           mass_displayed_0_to_14_A=float(np.trapz(density[shown], grid[shown])),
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
    return pd.read_csv(TDDFT, usecols=["state", "depth", "d", "S1", "eps_dft"])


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


def panel_variance_split(ax):
    b = variance_split()
    alph = sorted(b.alpha.unique())
    alph = [a for a in alph if a >= 0.875]
    w = 0.34
    for i, a in enumerate(alph):
        for j, dep in enumerate(DEPTHS):
            r = b[(np.abs(b.alpha - a) < 1e-9) & (b.depth == dep)]
            if not len(r):
                continue
            r = r.iloc[0]
            x = i + (j - 0.5) * w
            ax.bar(x, r.V_within_d, width=w * 0.86, color=C[dep], lw=0)
            ax.bar(x, r.V_between_d, width=w * 0.86, bottom=r.V_within_d,
                   color=C[dep], alpha=0.32, lw=0)
    ax.set_xticks(range(len(alph)))
    ax.set_xticklabels(["%.3g" % a for a in alph], rotation=0)
    ax.set_xlabel(r"$\eta$")
    ax.set_ylabel(r"$V$ (eV$^2$)")
    h = [Line2D([], [], color="0.45", lw=4, label=r"within $d$"),
         Line2D([], [], color="0.45", lw=4, alpha=0.32, label=r"between $d$"),
         Line2D([], [], color=C["B"], lw=4, label=LBL["B"]),
         Line2D([], [], color=C["I"], lw=4, label=LBL["I"])]
    ax.legend(handles=h, loc="upper left", ncol=1)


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

def panel_pd_endpoint(ax):
    """Separation distribution at the product endpoint, both environments."""
    h = endpoint_hist()
    for dep in DEPTHS:
        s = h[h.phase == dep].sort_values("distance_A")
        ax.fill_between(s.distance_A, 0, s.density, color=C[dep], alpha=0.25, lw=0)
        curve(ax, s.distance_A, s.density, dep)
    ax.axvline(6, color="0.6", lw=STYLE["lw_thin"], ls=":")
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$p(d)$")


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
    x0, x1 = -0.10, 4.55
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
    ax.set_ylim(-0.05, 4.90)
    ax.set_xlabel(r"triplet gap $\varepsilon_{\mathrm{DFT}}$ (eV)")
    ax.set_ylabel(r"lowest singlet excitation $S_1$ (eV)")
    ax.legend(handles=h, loc="upper left", handlelength=1.8)
    ax.annotate("slope " + f"{k:.3f}" + "\n" + f"$r={r:.3f}$" + "\n"
                + f"offset $+{off.mean():.3f}\pm{off.std(ddof=1)/np.sqrt(len(off)):.3f}$ eV",
                xy=(0.615, 0.30), xycoords="axes fraction", va="top",
                fontsize=STYLE["fs_ann"], linespacing=1.35)


SUMRULE = RUN / "20261105_crossover_sumrule_v1/outputs"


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


# --------------------------------------------------------------------------
# archive panels: the v9-v11 suite, redrawn in the v13 style
# --------------------------------------------------------------------------
KT = 1.0 / BETA            # eV per reduced energy unit, 330 K

# lambda bars: heights from lambda_full.csv, intervals from bootstrap_full.csv,
# both written by the same 2026-10-30 run and the same 200 replicates.


# donor-strength bins of donor_fes.csv: a point mass at zero, then four bins of
# equal width 0.25. Higher bins are empty in every state and are not drawn.
DONOR_X = np.array([0.0, 0.125, 0.375, 0.625, 0.875])
DONOR_P = ["p_0", "p_(0,.25]", "p_(.25,.5]", "p_(.5,.75]", "p_(.75,1]"]

# descriptor bases of the transfer diagonals; the same list the SI table quotes
BASES = {
    "S0": ["water_inward_alignment", "hb_donor_strength", "hb_acceptor_strength"],
    "S0+d": ["water_inward_alignment", "hb_donor_strength", "hb_acceptor_strength",
             "oh_e_distance_A"],
    "S0+d+rg": ["water_inward_alignment", "hb_donor_strength", "hb_acceptor_strength",
                "oh_e_distance_A", "rg_A"],
    "E5": ["water_inward_alignment", "hb_donor_strength", "hb_acceptor_strength",
           "oh_e_distance_A", "oh_e_dz_A", "rg_A", "near_OH_2A_mass_fraction",
           "circular_resultant"],
}
DIAG_ALPHA = 1.0
BASE_LABEL = {"S0": r"$S_0$", "S0+d": r"$S_0+d$", "S0+d+rg": r"$S_0+d+r_g$",
              "E5": r"$E_5$"}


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


def hb_row(dep, alpha, tol=1e-2):
    """Row of the donor table at one state; its alpha is stored rounded to 1e-4."""
    g = hb_decomposition()
    g = g[g.depth == dep]
    r = g.iloc[int(np.argmin(np.abs(g.alpha.to_numpy(float) - alpha)))]
    return r if abs(float(r.alpha) - alpha) <= tol else None


def panel_variance_decomposition(ax):
    """Donor-hydrogen-bond split of the gap variance at two states."""
    picks = (0.9375, 0.984375)
    w = 0.36
    for i, a in enumerate(picks):
        for j, dep in enumerate(DEPTHS):
            r = hb_row(dep, a)
            if r is None:
                continue
            x = i + (j - 0.5) * w
            ax.bar(x, r.V_within, width=w * 0.88, color=C[dep], lw=0, zorder=2)
            ax.bar(x, r.V_between, width=w * 0.88, bottom=r.V_within,
                   color=C[dep], alpha=0.32, lw=0, zorder=2)
            ax.annotate(f"{r.V_total:.2f}", xy=(x, r.V_total), xytext=(0, 2),
                        textcoords="offset points", ha="center",
                        fontsize=STYLE["fs_ann"])
    ax.set_xticks(range(len(picks)))
    ax.set_xticklabels([r"$\eta=%.4g$" % a for a in picks])
    ax.set_xlim(-0.55, len(picks) - 0.45)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"$V$ (eV$^2$)")
    h = [Patch(facecolor=C[d], lw=0, label=LBL[d]) for d in DEPTHS]
    h += [Patch(facecolor="0.45", lw=0, label=r"within $D$"),
          Patch(facecolor="0.45", alpha=0.32, lw=0, label=r"between $D$")]
    ax.legend(handles=h, loc="upper left", ncol=1, handlelength=1.2)


def panel_donor_fes(ax):
    """Free energy of the donor strength, one curve per state and environment.

    The table stores bin populations, not densities, so the panel plots
    -kT ln p on the four bins of equal width; a common offset is removed by
    subtracting each curve's minimum. The bin at zero is a point mass and is
    drawn as a filled symbol.
    """
    f = donor_fes()
    for a, lw, alpha in ((0.9375, STYLE["lw_thin"], 0.55), (1.0, STYLE["lw"], 1.0)):
        for dep in DEPTHS:
            r = f[(np.abs(f.alpha - a) < 1e-6) & (f.depth == dep)]
            if not len(r):
                continue
            p = r.iloc[0][DONOR_P].to_numpy(float)
            F = -KT * np.log(np.clip(p, 1e-6, None))
            F -= F.min()
            ax.plot(DONOR_X[1:], F[1:], color=C[dep], ls=LS[dep], lw=lw, alpha=alpha,
                    marker=M[dep], ms=STYLE["ms"], mfc="white", mew=0.9,
                    solid_capstyle="round")
            ax.plot(DONOR_X[0], F[0], marker=M[dep], ms=STYLE["ms_big"], ls="",
                    color=C[dep], alpha=alpha, mfc=C[dep], mew=0)
    ax.set_xlim(-0.12, 1.15)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"donor strength $\sigma$")
    ax.set_ylabel(r"$F(\sigma)-F_{\min}$ (eV)")
    h = [Line2D([], [], color=C[d], ls=LS[d], marker=M[d], ms=STYLE["ms"],
                lw=STYLE["lw"], mfc="white", mew=0.9,
                alpha=1.0 if a == 1.0 else 0.55,
                label=f"{LBL[d]}, " + r"$\eta=%g$" % a)
         for a in (0.9375, 1.0) for d in DEPTHS]
    ax.legend(handles=h, loc="upper right", ncol=2, columnspacing=0.8)


def panel_donor_population(ax):
    """Probability that the hydroxide moiety donates a hydrogen bond."""
    h = hb_decomposition()
    for dep in DEPTHS:
        g = h[h.depth == dep].sort_values("alpha")
        curve(ax, g.alpha, g.p1, dep)
    ax.set_xlim(-0.045, 1.045)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel(r"$p_1=P(D=1)$")
    env_legend(ax, loc="upper left")


def _r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def cross_ancestor_fit(d, cols, alpha, dep):
    """Fit the gap on descriptors to two ancestors, predict the third.

    Every ancestor in turn is held out, so the prediction is a genuine transfer
    between starting structures rather than a within-ensemble fit.
    """
    g = d[(np.abs(d.alpha - alpha) < 1e-6) & (d.depth == dep)]
    gb = d[(np.abs(d.alpha - alpha) < 1e-6) & (d.depth == "B")]
    obs, pred, var = [], [], []
    for anc in sorted(g.ancestor.unique()):
        tr, te = gb[gb.ancestor != anc], g[g.ancestor == anc]
        if len(tr) < 30 or len(te) < 12:
            continue
        X = np.column_stack([np.ones(len(tr)), tr[cols].to_numpy(float)])
        b, *_ = np.linalg.lstsq(X, tr.eps.to_numpy(float), rcond=None)
        r = tr.eps.to_numpy(float) - X @ b
        Xi = np.column_stack([np.ones(len(te)), te[cols].to_numpy(float)])
        obs.append(te.eps.to_numpy(float))
        pred.append(Xi @ b)
        var.append(r.var(ddof=1))
    if not obs:
        return None
    return dict(obs=np.concatenate(obs), pred=np.concatenate(pred), s2=float(np.mean(var)))


def _diag_alphas():
    d = desc_pool()
    al = sorted(d.alpha.unique())
    return [a for a in al if len(d[(np.abs(d.alpha - a) < 1e-6) & (d.depth == "B")]) >= 80]


def panel_diagonal(base, dep):
    """Computed against transferred gap for one descriptor basis."""
    cols = BASES[base]
    d = desc_pool()

    def draw(ax):
        v = cross_ancestor_fit(d, cols, DIAG_ALPHA, dep)
        if v is None:
            raise RuntimeError(f"{base}/{dep}: no held-out ancestor has enough frames")
        ax.scatter(v["obs"], v["pred"], s=13, marker=M[dep], color=C[dep],
                   alpha=0.45, edgecolors="none")
        lo = float(min(v["obs"].min(), v["pred"].min())) - 0.3
        hi = float(max(v["obs"].max(), v["pred"].max())) + 0.3
        ax.plot([lo, hi], [lo, hi], color="0.45", lw=STYLE["lw_thin"], ls="--", zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel(r"computed $\varepsilon$ (eV)")
        ax.set_ylabel(r"transferred $\varepsilon$ (eV)")
        ax.annotate(r"$R^2=" + f"{_r2(v['obs'], v['pred']):.2f}" + "$",
                    xy=(0.04, 0.96), xycoords="axes fraction", va="top",
                    fontsize=STYLE["fs_ann"])
        ax.annotate("bias " + f"{np.mean(v['pred'] - v['obs']):+.2f}" + " eV",
                    xy=(0.04, 0.84), xycoords="axes fraction", va="top",
                    fontsize=STYLE["fs_ann"])
        w1 = float(np.mean(np.abs(np.sort(v["pred"]) - np.sort(v["obs"]))))
        ax.annotate(r"$W_1=" + f"{w1:.2f}" + "$ eV", xy=(0.04, 0.73),
                    xycoords="axes fraction", va="top", fontsize=STYLE["fs_ann"])
        ax.annotate(_short(dep), xy=(0.96, 0.05), xycoords="axes fraction",
                    ha="right", color=C[dep], fontsize=STYLE["fs_ann"])
    return draw


def panel_variance_diagonal(base, dep):
    """Computed against transferred gap variance, one point per state."""
    cols = BASES[base]
    d = desc_pool()

    def draw(ax):
        xo, yp = [], []
        for a in _diag_alphas():
            v = cross_ancestor_fit(d, cols, a, dep)
            if v is None:
                continue
            xo.append(float(v["obs"].var(ddof=1)))
            yp.append(float(v["pred"].var(ddof=1) + v["s2"]))
        xo, yp = np.asarray(xo), np.asarray(yp)
        ax.scatter(xo, yp, s=22, marker=M[dep], color=C[dep], edgecolors="none")
        m = float(max(xo.max(), yp.max())) * 1.08
        ax.plot([0, m], [0, m], color="0.45", lw=STYLE["lw_thin"], ls="--", zorder=1)
        ax.set_xlim(0, m)
        ax.set_ylim(0, m)
        ax.set_xlabel(r"computed $V$ (eV$^2$)")
        ax.set_ylabel(r"transferred $V$ (eV$^2$)")
        ax.xaxis.set_major_locator(MaxNLocator(4, prune="both"))
        ax.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
        ax.annotate(r"$R^2=" + f"{_r2(xo, yp):.2f}" + "$", xy=(0.05, 0.90),
                    xycoords="axes fraction", va="top", fontsize=STYLE["fs_ann"])
        ax.annotate(_short(dep), xy=(0.96, 0.12), xycoords="axes fraction",
                    ha="right", color=C[dep], fontsize=STYLE["fs_ann"])
    return draw


def _short(dep):
    return "bulk" if dep == "B" else "interface"


def panel_bias_heatmap(ax):
    """Absolute interface bias of every descriptor basis at every state."""
    extra = {"inward": ["water_inward_alignment"],
             "acceptor": ["hb_acceptor_strength"],
             "donor": ["hb_donor_strength"],
             "S0+a": ["water_inward_alignment", "hb_acceptor_strength"],
             "S0+cn": BASES["S0"] + ["cn_defect"]}
    allb = dict(extra)
    allb.update(BASES)
    d = desc_pool()
    al = _diag_alphas()
    mat, names = [], []
    for k, cols in allb.items():
        row = []
        for a in al:
            v = cross_ancestor_fit(d, cols, a, "I")
            row.append(float(np.mean(v["pred"] - v["obs"])) if v else np.nan)
        if np.isfinite(row).any():
            mat.append(np.abs(row))
            names.append(k)
    M = np.asarray(mat)
    im = ax.imshow(M, aspect="auto", cmap="YlOrRd", origin="lower",
                   interpolation="bicubic", vmin=0, vmax=float(np.nanmax(M)))
    ax.set_xticks(range(len(al)))
    ax.set_xticklabels(["%.3g" % a for a in al])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel(r"Hamiltonian parameter $\eta$")
    ax.set_ylabel("descriptor basis")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isfinite(M[i, j]):
                continue
            ax.annotate("%.2f" % M[i, j], xy=(j, i), ha="center", va="center",
                        fontsize=STYLE["fs_ann"] - 0.5,
                        color="white" if M[i, j] > 0.55 * np.nanmax(M) else "0.15")
    ax.set_xticks(np.arange(-0.5, len(al), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names), 1), minor=True)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label(r"$|\langle\varepsilon_{\rm pred}-\varepsilon_{\rm comp}\rangle|$ (eV)",
                 fontsize=STYLE["fs_legend"])
    cb.ax.tick_params(labelsize=STYLE["fs_tick"])


def _k3(dep):
    """Third cumulant from the 2026-10-30 full-MBAR point estimates."""
    a, k = series(dep, "kappa3")
    return a, k


def panel_spectrum(ax):
    """Variance spectrum along the interpolation, with its centroid."""
    for dep in DEPTHS:
        g = dense_path().query("depth == @dep")
        a, V = g.alpha.to_numpy(float), g["var"].to_numpy(float)
        norm = np.trapz(V, a)
        ax.plot(a, V / norm, color=C[dep], ls=LS[dep], lw=STYLE["lw"])
        ax.axvline(np.trapz(a * V, a) / norm, color=C[dep],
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


def panel_chi_residual(ax):
    """Dipole contrast less the common-slope prediction, by environment."""
    q = chi_cases()
    d = q.oh_e.to_numpy(float)
    y = -q.s.to_numpy(float)
    b0 = float(np.dot(d, y) / np.dot(d, d))
    ax.axhline(0, color="0.6", lw=STYLE["lw_thin"], ls="--", zorder=1)
    txt = []
    for dep in DEPTHS:
        m = (q.depth == dep).to_numpy(bool)
        r = y[m] - b0 * d[m]
        ax.scatter(d[m], r, s=13, marker=M[dep], color=C[dep], alpha=0.85,
                   edgecolors="none", zorder=3)
        mu = float(r.mean())
        se = float(r.std(ddof=1) / np.sqrt(len(r)))
        ax.axhline(mu, color=C[dep], lw=STYLE["lw"], zorder=2)
        ax.fill_between([1.6, 10.6], mu - se, mu + se, color=C[dep],
                        alpha=STYLE["band_alpha"], lw=0, zorder=1)
        txt.append(_short(dep) + f" {mu:+.2f}")
    ax.set_xlim(1.6, 10.6)
    ax.set_xlabel(r"$d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$|\chi_\varepsilon|-q_{\rm com}d$ ($e\,\mathrm{\AA}$)")
    ax.annotate("   ".join(txt), xy=(0.04, 0.95), xycoords="axes fraction",
                va="top", fontsize=STYLE["fs_ann"])


def _mbar(eps, alpha, iters=4000, tol=1e-10):
    """MBAR state weights of a set of frames; the row constant cancels."""
    st = np.array(sorted(set(np.round(alpha, 8))))
    idx = np.searchsorted(st, np.round(alpha, 8))
    U = st[None, :] * eps[:, None]
    U -= U.min(axis=1, keepdims=True)
    cnt = np.bincount(idx, minlength=len(st)).astype(float)
    f = np.zeros(len(st))
    for _ in range(iters):
        ld = np.logaddexp.reduce(f[None, :] - U + np.log(cnt)[None, :], axis=1)
        fn = -np.logaddexp.reduce(-U - ld[:, None], axis=0)
        fn -= fn[0]
        if np.max(np.abs(fn - f)) < tol:
            f = fn
            break
        f = fn
    ld = np.logaddexp.reduce(f[None, :] - U + np.log(cnt)[None, :], axis=1)
    return st, np.exp(f[None, :] - U - ld[:, None])


def _state_weights(depth, ancestor=None):
    """Weights of one environment, or of one of its ancestors, cached."""
    def build():
        g = desc_pool()
        g = g[g.depth == depth]
        if ancestor is not None:
            g = g[g.ancestor == ancestor]
        eps = g.eps.to_numpy(float)
        dist = g.oh_e_distance_A.to_numpy(float)
        ok = np.isfinite(eps) & np.isfinite(dist)
        st, W = _mbar(BETA * eps[ok], g.alpha.to_numpy(float)[ok])
        return st, W, g[ok].reset_index(drop=True)
    return _cached(f"w{depth}{ancestor}", build)


def _wls(x, y, w):
    """Weighted straight line; returns slope, intercept, R2, se(slope), ESS."""
    sw = w.sum()
    mx, my = (w * x).sum() / sw, (w * y).sum() / sw
    sxx = (w * (x - mx) ** 2).sum()
    sxy = (w * (x - mx) * (y - my)).sum()
    b = sxy / sxx
    a = my - b * mx
    r = y - (a + b * x)
    sse = (w * r * r).sum()
    sst = (w * (y - my) ** 2).sum()
    ess = sw ** 2 / (w ** 2).sum()
    return b, a, 1 - sse / sst, np.sqrt(sse / ((ess - 2) * sxx)), ess


def _slope(depth, ancestor, alpha, lo=2.0, hi=9.0, min_n=60):
    """Conditional slope of the gap on d at one state, MBAR weighted."""
    st, W, g = _state_weights(depth, ancestor)
    k = int(np.argmin(np.abs(st - alpha)))
    w = W[:, k]
    dist = g.oh_e_distance_A.to_numpy(float)
    m = (dist >= lo) & (dist <= hi) & (w > 0)
    if m.sum() < min_n:
        return None
    b, a, r2v, se, ess = _wls(dist[m], g.eps.to_numpy(float)[m], w[m])
    return dict(slope=b, intercept=a, r2=r2v, se=se, ess=ess, n=int(m.sum()),
                dbar=float((w[m] * dist[m]).sum() / w[m].sum()))


def panel_conditional_slope(ax):
    """Gap against separation at the product endpoint, MBAR weighted.

    The interval on the slope is the spread over the three ancestors, not the
    within-ensemble standard error: the frames of one ancestor are correlated,
    and the wider number is the honest one.
    """
    d = desc_pool()
    got, spread = {}, {}
    for dep in DEPTHS:
        v = _slope(dep, None, 1.0)
        if v is None:
            continue
        g = d[(d.depth == dep) & (np.abs(d.alpha - 1.0) < 1e-6)]
        ax.set_rasterization_zorder(2.5)
        ax.scatter(g.oh_e_distance_A, g.eps, s=6, marker=M[dep], color=C[dep],
                   alpha=0.22, edgecolors="none", rasterized=True, zorder=2)
        xx = np.linspace(2.0, 9.0, 40)
        ax.plot(xx, v["intercept"] + v["slope"] * xx, color=C[dep], lw=STYLE["lw"],
                zorder=3)
        got[dep] = v
        anc = [_slope(dep, k, 1.0) for k in sorted(d.ancestor.unique(), key=str)]
        anc = [x["slope"] for x in anc if x is not None]
        spread[dep] = float(np.std(anc, ddof=1)) if len(anc) > 1 else v["se"]
    ypos = 0.96
    for dep in DEPTHS:
        if dep not in got:
            continue
        v = got[dep]
        lab = (_short(dep) + "  " + r"$" + f"{v['slope']:.2f}" + r"\pm"
               + f"{spread[dep]:.2f}" + r"$  $R^2=" + f"{v['r2']:.2f}" + "$")
        ax.annotate(lab, xy=(0.04, ypos), xycoords="axes fraction",
                    va="top", fontsize=STYLE["fs_ann"], color=C[dep])
        ypos -= 0.10
    if "B" in got and "I" in got:
        de = (got["I"]["intercept"] + got["I"]["slope"] * 5.0
              - got["B"]["intercept"] - got["B"]["slope"] * 5.0)
        ax.annotate(r"$\Delta\varepsilon(5\,\AA)=" + f"{de:+.2f}" + "$ eV",
                    xy=(0.04, 0.06), xycoords="axes fraction", fontsize=STYLE["fs_ann"])
    ax.set_xlim(2.0, 9.0)
    ax.set_xlabel(r"$d_{\mathrm{OH-e}}$ ($\mathrm{\AA}$)")
    ax.set_ylabel(r"$\varepsilon$ (eV)")
    h = [Line2D([], [], color=C[d], marker=M[d], ls="", ms=STYLE["ms"], label=LBL[d])
         for d in DEPTHS]
    ax.legend(handles=h, loc="lower right")


# --------------------------------------------------------------------------
# product-endpoint transfer: computed against predicted gap
# Ported from revision_20261028/transfer/plot_transfer.py so that the panel is
# drawn by this script, with STYLE, instead of by a second plotting stack.
# --------------------------------------------------------------------------
PRED_MODEL = {"hb": "HB", "full": "HB+d+rg"}
PRED_ROW = {"hb": "Hydrogen-bond structure",
            "full": "Structure + electron geometry"}
PRED_COLUMN = {"B": "Bulk-like interior", "I": "Interface, bulk-trained law"}


@lru_cache(maxsize=None)
def _pred_limits():
    """One axis range for the four transfer panels, as in the source stack."""
    d = transfer_pred()
    v = d[d.model.isin(PRED_MODEL.values())][["eps", "pred"]].to_numpy(float)
    lo, hi = float(v.min()), float(v.max())
    pad = max(0.25, 0.08 * (hi - lo))
    return (np.floor((lo - pad) * 2) / 2, np.ceil((hi + pad) * 2) / 2)


def panel_pred_scatter(depth, key):
    """Computed against predicted product-endpoint gap, one descriptor basis.

    Filled points lie inside the bulk descriptor ranges, hollow points outside.
    The statistics use every point of the panel, as in the source pipeline.
    """
    def draw(ax):
        g = transfer_pred()
        g = g[(g.model == PRED_MODEL[key]) & (g.depth == depth)]
        if g.empty:
            raise RuntimeError(f"no transfer prediction for {depth}/{key}")
        x, y = g.eps.to_numpy(float), g.pred.to_numpy(float)
        lim = _pred_limits()
        ax.plot(lim, lim, color="0.6", lw=STYLE["lw_thin"], ls=(0, (4, 3)),
                zorder=1)
        inside = np.ones(len(g), bool) if depth == "B" else \
            g.common_box.astype(str).str.lower().isin(["true", "1"]).to_numpy()
        for fill in (True, False):
            m = inside == fill
            if not m.any():
                continue
            # kept as vectors: a few hundred points per panel, and an
            # alpha-rasterized scatter written to PDF loses its soft mask here
            ax.scatter(x[m], y[m], s=STYLE["ms"] ** 2, marker=M[depth],
                       facecolors=C[depth] if fill else "none",
                       edgecolors=C[depth], linewidths=0.45,
                       alpha=0.45 if fill else 0.9,
                       zorder=3 if fill else 2)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        err = y - x
        r2 = 1.0 - float((err ** 2).sum() / ((x - x.mean()) ** 2).sum())
        ax.annotate(f"$R^2={r2:.2f}$" + "\n"+ f"RMSE $={np.sqrt((err**2).mean()):.2f}$ eV",
                    xy=(0.04, 0.95), xycoords="axes fraction", va="top",
                    fontsize=STYLE["fs_ann"])
        ax.annotate(f"bias $={err.mean():+.2f}$ eV", xy=(0.96, 0.05),
                    xycoords="axes fraction", ha="right", va="bottom",
                    fontsize=STYLE["fs_ann"])
        ax.set_xlabel(r"$\varepsilon_{\rm comp}$ (eV)")
        ax.set_ylabel(r"$\varepsilon_{\rm pred}$ (eV)")
    return draw


def pred_grid(path: Path):
    """Rows are the descriptor basis, columns the environment."""
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.75))
    for i, key in enumerate(("hb", "full")):
        for j, dep in enumerate(DEPTHS):
            panel_pred_scatter(dep, key)(axes[i, j])
            letter(axes[i, j], "abcd"[2 * i + j])
        box = axes[i, 0].get_position()
        fig.text(0.022, 0.5 * (box.y0 + box.y1), PRED_ROW[key], rotation=90,
                 va="center", ha="center", fontsize=STYLE["fs_label"])
    for j, dep in enumerate(DEPTHS):
        box = axes[0, j].get_position()
        fig.text(0.5 * (box.x0 + box.x1), 0.930, PRED_COLUMN[dep],
                 ha="center", va="bottom", fontsize=STYLE["fs_label"])
    fig.subplots_adjust(left=0.155, right=0.985, bottom=0.095, top=0.885,
                        wspace=0.22, hspace=0.24)
    save(fig, path, panel_axes=list(axes.ravel()), panel_ids=list("abcd"))
    return path


# --------------------------------------------------------------------------
# potential validation: parity of the two MACELES potentials on frozen eval sets
# --------------------------------------------------------------------------
MLP = Path("/public/home/yyang/workspace/hydrated-electron/01.mlp-train/model")
PARITY_FILES = {
    ("train", "ini"): MLP / "ini/eval-train-ini.xyz",
    ("train", "fin"): MLP / "fin/eval-train-fin.xyz",
    ("dft", "ini"): MLP / "ini/eval-dft_pairs-ini.xyz",
    ("dft", "fin"): MLP / "fin/eval-dft_pairs-fin.xyz",
}
PARITY_POINTS = 150_000      # scatter sample per force panel; statistics use all atoms
# the panel label names the data set only; which potential and which state are
# carried by the caption, and the INI/FIN checkpoint tags are not used here
PARITY_LABEL = {("train", "ini"): "training set", ("train", "fin"): "training set",
                ("dft", "ini"): "validation set", ("dft", "fin"): "validation set"}


def _empty_stats():
    return dict(n=0, s1=0.0, s2=0.0, d=0.0, ad=0.0, sq=0.0)


def _close(stats):
    n = stats["n"]
    mean = stats["s1"] / n
    sst = stats["s2"] - n * mean * mean
    return dict(n=n, mae=stats["ad"] / n, rmse=float(np.sqrt(stats["sq"] / n)),
                bias=stats["d"] / n, r2=1.0 - stats["sq"] / sst if sst > 0 else np.nan)


@lru_cache(maxsize=None)
def parity(kind, state):
    """Stream one eval extxyz once.

    The comment line carries REF_energy and MACE_energy; every atom line carries
    the reference and the predicted force in columns 5-7 and 8-10. Energy and
    force statistics run over every frame and atom, so the reported errors are
    exact. The scatter keeps a uniform sample: the stride doubles whenever the
    buffer passes twice the budget, which keeps the sample spread over the whole
    file instead of its first frames.
    """
    path = PARITY_FILES[(kind, state)]
    es, fs = _empty_stats(), _empty_stats()
    e_ref, e_pred = [], []
    buf_ref, buf_pred = [], []
    stride, taken = 1, 0
    with path.open("r", encoding="utf-8") as h:
        while True:
            line = h.readline()
            if not line:
                break
            if not line.strip():
                continue
            natoms = int(line)
            meta = h.readline()
            ref = pred = None
            for tok in meta.split():
                if tok.startswith("REF_energy="):
                    ref = float(tok[len("REF_energy="):])
                elif tok.startswith("MACE_energy="):
                    pred = float(tok[len("MACE_energy="):])
            if ref is None or pred is None:
                raise RuntimeError(f"{path.name}: frame without REF_energy/MACE_energy")
            e_ref.append(ref / natoms)
            e_pred.append(pred / natoms)
            _acc(es, ref / natoms, pred / natoms)
            block = np.empty((natoms, 6))
            for i in range(natoms):
                f = h.readline().split()
                block[i] = [float(x) for x in f[4:10]]
            rf, pf = block[:, :3].ravel(), block[:, 3:].ravel()
            _acc_many(fs, rf, pf)
            buf_ref.append(rf[taken % stride::stride])
            buf_pred.append(pf[taken % stride::stride])
            taken += rf.size
            if sum(x.size for x in buf_ref) > 2 * PARITY_POINTS:
                buf_ref = [np.concatenate(buf_ref)[::2]]
                buf_pred = [np.concatenate(buf_pred)[::2]]
                stride *= 2
    f_ref = np.concatenate(buf_ref)
    f_pred = np.concatenate(buf_pred)
    if f_ref.size > PARITY_POINTS:
        f_ref, f_pred = f_ref[::2], f_pred[::2]
    return dict(kind=kind, state=state, nframes=len(e_ref), ncomp=int(taken),
                atoms=int(taken // 3),
                e_ref=np.asarray(e_ref), e_pred=np.asarray(e_pred),
                f_ref=f_ref, f_pred=f_pred,
                energy=_close(es), force=_close(fs))


def _acc(stats, ref, pred):
    d = pred - ref
    stats["n"] += 1
    stats["s1"] += ref
    stats["s2"] += ref * ref
    stats["d"] += d
    stats["ad"] += abs(d)
    stats["sq"] += d * d


def _acc_many(stats, ref, pred):
    d = pred - ref
    stats["n"] += int(ref.size)
    stats["s1"] += float(ref.sum())
    stats["s2"] += float((ref * ref).sum())
    stats["d"] += float(d.sum())
    stats["ad"] += float(np.abs(d).sum())
    stats["sq"] += float((d * d).sum())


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


def vardiag_grid(items, path: Path):
    """Variance diagonals: one row per descriptor basis, one column per environment.

    Each point is one state of the interpolation. The abscissa is the variance of
    the computed gap and the ordinate the variance the transferred conditional law
    would predict, residual variance included. The row labels name the basis.
    """
    fig, axes = plt.subplots(len(BASES), len(DEPTHS), figsize=(7.1, 7.0))
    for i, base in enumerate(BASES):
        for j, dep in enumerate(DEPTHS):
            panel_variance_diagonal(base, dep)(axes[i, j])
        box = axes[i, 0].get_position()
        fig.text(0.030, 0.5 * (box.y0 + box.y1), BASE_LABEL[base], rotation=90,
                 va="center", ha="center", fontsize=STYLE["fs_label"])
    fig.subplots_adjust(left=0.175, right=0.990, bottom=0.055, top=0.985,
                        wspace=0.42, hspace=0.46)
    save(fig, path, panel_axes=list(axes.ravel()),
         panel_ids=[f"p{i + 1}" for i in range(axes.size)],
         require_panel_labels=False)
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
WHERE = {"main": FIG, "panels": FIG / "panels", "geometry": FIG / "archive",
         "archive": FIG / "archive", "si": FIG, "transfer": FIG / "archive"}

# panels whose tick labels or colorbar need more room than the default frame
ADJUST = {"bias_heatmap": dict(left=0.205, bottom=0.205, right=0.90),
          "Figure_S10": dict(right=0.865),
          "Figure_S11": dict(right=0.865)}


def wanted(only, group):
    """--only archive runs every restored group; everything else is literal."""
    if only == "all":
        return True
    if only == "archive":
        return group in ARCHIVE
    return group == only


def _diag_items():
    """Descriptor diagnostics use descriptive names because they are not cited."""
    out = []
    for base in BASES:
        tag = base.replace("+", "p")
        for dep in DEPTHS:
            out.append((f"diagonal_{tag}_{dep}", panel_diagonal(base, dep), "archive"))
    out.append(("bias_heatmap", panel_bias_heatmap, "archive"))
    for base in BASES:
        tag = base.replace("+", "p")
        for dep in DEPTHS:
            out.append((f"variance_diagonal_{tag}_{dep}",
                        panel_variance_diagonal(base, dep), "archive"))
    return out


GROUPS = {
    "main": [("Figure_1a_overview", panel_schedule, "panels"),
             ("Figure_1b_variance", panel_variance, "panels"),
             ("Figure_2a_integrated_works", panel_coordinates, "panels"),
             ("Figure_2b_skewness", panel_skewness, "panels"),
             ("Figure_3a_separation_density", panel_pd, "panels"),
             ("Figure_3b_separated_population", panel_pfar, "panels"),
             ("Figure_4a_gap_vs_separation", panel_eps_given_d, "panels"),
             ("Figure_4b_field_response", panel_chi, "panels")],
    "geometry": [("mean_gap", panel_mu, "archive"),
                 ("separation_mean", panel_separation, "archive"),
                 ("separation_vs_eta", panel_sep_vs_eta, "archive"),
                 ("separation_density_096875", panel_pd, "archive"),
                 ("variance_split", panel_variance_split, "archive"),
                 ("gap_vs_separation", panel_eps_given_d, "archive"),
                 ("endpoint_separation_density", panel_pd_endpoint, "archive")],
    "si": [("Figure_S15", panel_pd_states, "main"),
           ("Figure_S13", panel_state_energy, "main"),
           ("Figure_S8", panel_density_d, "main"),
           ("Figure_S9", panel_rg_mean, "main"),
           ("Figure_S14", panel_field, "main"),
           ("Figure_S12", panel_singlet_gap, "main"),
           ("Figure_S17", panel_balance, "main")],
    "thermo": [("Figure_S5", panel_mean_interval, "main"),
               ("variance_interval", panel_variance_interval, "archive"),
               ("Figure_S6", panel_free_energy, "main"),
               ("Figure_S7", panel_lambda, "main"),
               ("Figure_S3", panel_spectrum, "main"),
               ("Figure_S4", panel_kappa3, "main")],
    "dist": [("Figure_S10", panel_gap_bulk, "main"),
             ("Figure_S11", panel_gap_interface, "main")],
    "decomp": [("variance_decomposition", panel_variance_decomposition, "archive"),
               ("donor_free_energy_surface", panel_donor_fes, "archive"),
               ("donor_population", panel_donor_population, "archive")],
    "diag": _diag_items(),
    "transfer": [("field_response", panel_chi, "archive"),
                 ("field_response_residual", panel_chi_residual, "archive"),
                 ("conditional_gap_slope", panel_conditional_slope, "archive")],
    "parity": [("parity_energy_train_ini", panel_parity("train", "ini", "energy"), "archive"),
               ("parity_force_train_ini", panel_parity("train", "ini", "force"), "archive"),
               ("parity_energy_train_fin", panel_parity("train", "fin", "energy"), "archive"),
               ("parity_force_train_fin", panel_parity("train", "fin", "force"), "archive"),
               ("parity_energy_dft_ini", panel_parity("dft", "ini", "energy"), "archive"),
               ("parity_force_dft_ini", panel_parity("dft", "ini", "force"), "archive"),
               ("parity_energy_dft_fin", panel_parity("dft", "fin", "energy"), "archive"),
               ("parity_force_dft_fin", panel_parity("dft", "fin", "force"), "archive")],
}
ARCHIVE = ("thermo", "dist", "decomp", "diag", "transfer", "parity")

# layout, name, draws, output directory, panel group that owns it
COMPOSITES = (
    ("image_pair", "Figure_1", [panel_schedule, panel_variance], "main", "main"),
    ("pair", "mean_gap_and_variance", [panel_mu, panel_variance], "archive", "geometry"),
    ("pair", "Figure_2", [panel_coordinates, panel_skewness], "main", "main"),
    ("pair", "Figure_4", [panel_eps_given_d, lambda ax: panel_chi(ax, inset=True)],
     "main", "main"),
    ("pair", "Figure_3", [panel_pd, panel_pfar], "main", "main"),
    ("pair", "Figure_S16", [panel_pmf_bulk, panel_pmf_iface], "main", "si"),
    ("quad", "Figure_S1", [panel_parity("train", "ini", "energy"),
                           panel_parity("train", "fin", "energy"),
                           panel_parity("dft", "ini", "energy"),
                           panel_parity("dft", "fin", "energy")], "main", "parity"),
    ("quad", "Figure_S2", [panel_parity("train", "ini", "force"),
                           panel_parity("train", "fin", "force"),
                           panel_parity("dft", "ini", "force"),
                           panel_parity("dft", "fin", "force")], "main", "parity"),
    ("vardiag", "variance_diagonal_grid", [base for base in BASES], "archive", "diag"),
    ("predgrid", "endpoint_prediction_scatter",
     [panel_pred_scatter(dep, key) for key in ("hb", "full") for dep in DEPTHS],
     "archive", "transfer"),
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "archive", *GROUPS], default="all")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--figures", nargs="+", metavar="NAME",
                    help="redraw named panels or composites; Figure_3 includes Figure_4")
    a = ap.parse_args()

    names = {name for items in GROUPS.values() for name, _, _ in items}
    names.update(item[1] for item in COMPOSITES)
    if a.figures and set(a.figures) - names:
        ap.error("unknown figure(s): " + ", ".join(sorted(set(a.figures)-names)))
    if a.figures and "Figure_3" in a.figures:
        a.figures = sorted(set(a.figures) | {"Figure_4"})

    if a.list:
        for k, v in GROUPS.items():
            for name, _, _ in v:
                print(f"{k:9s} {name}")
        for _, name, _, _, group in COMPOSITES:
            print(f"{group:9s} {name} (composite)")
        return

    manifest, t0 = [], time.time()
    for group, items in GROUPS.items():
        if not wanted(a.only, group):
            continue
        for name, draw, where in items:
            if a.figures and name not in a.figures:
                continue
            t = time.time()
            path = WHERE[where] / f"{name}.pdf"
            single(draw, path, **ADJUST.get(name, {}))
            dt = time.time() - t
            manifest.append(dict(panel=name, group=group, file=str(path), seconds=round(dt, 2)))
            print(f"  {name:28s} {dt:6.2f}s  {path.relative_to(HERE)}")

    for layout, name, draws, where, group in COMPOSITES:
        if not wanted(a.only, group):
            continue
        if a.figures and name not in a.figures:
            continue
        t = time.time()
        path = WHERE[where] / f"{name}.pdf"
        if layout == "vardiag":
            vardiag_grid(draws, path)
        elif layout == "predgrid":
            pred_grid(path)
        elif layout == "image_pair":
            image_pair(draws[0], draws[1], path)
        elif layout == "pair":
            pair(draws, list("abcd")[:len(draws)], path)
        else:
            quad(draws, list("abcd")[:len(draws)], path)
        dt = time.time() - t
        if name == "Figure_3":
            density, checks = separation_density()
            density.to_csv(FIG / "Figure_3.source.csv", index=False)
            layout_check = json.loads(path.with_suffix(".alignment.json").read_text())
            reference = json.loads((FIG / "Figure_4.alignment.json").read_text())
            actual = layout_check["layout"]["panels"]
            expected = reference["layout"]["panels"]
            if len(actual) != 2 or len(expected) != 2:
                raise ValueError("Fig. 3 / Fig. 4 panel count mismatch")
            deviation = max(abs(x-y) for got, want in zip(actual, expected)
                            for x, y in zip(got["bbox_pt"], want["bbox_pt"]))
            if deviation > 1e-6:
                raise ValueError("Fig. 3 / Fig. 4 plot rectangles differ")
            report = dict(data=checks, layout_verdict=layout_check["verdict"],
                          figure3_figure4_max_plot_rectangle_difference_pt=deviation,
                          density_method="MBAR-weighted reflected Gaussian KDE; bandwidth 0.40 A",
                          display_range_A=[0, 14],
                          population_method="Unsmoothed d>6 A indicator, frozen MBAR estimates")
            (FIG / "Figure_3.data-audit.json").write_text(json.dumps(report, indent=2)+"\n")
            print(json.dumps(report, indent=2), flush=True)
        manifest.append(dict(panel=name, group=group, file=str(path),
                             seconds=round(dt, 2)))
        print(f"  {name:28s} {dt:6.2f}s  {path.relative_to(HERE)}")

    # The uncited transfer scatter is drawn here from predictions.csv using
    # the same statistics definition as the earlier standalone pipeline.

    if a.figures and (FIG / "figure_manifest.json").exists():
        previous = json.loads((FIG / "figure_manifest.json").read_text())
        replaced = {entry["panel"] for entry in manifest}
        manifest = [entry for entry in previous.get("panels", [])
                    if entry["panel"] not in replaced] + manifest
    (FIG / "figure_manifest.json").write_text(json.dumps(
        dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), total_s=round(time.time() - t0, 1),
             style=STYLE, panels=manifest), indent=2))
    print(f"total {time.time() - t0:.1f}s, {len(manifest)} files, manifest -> figures/figure_manifest.json")


if __name__ == "__main__":
    main()
