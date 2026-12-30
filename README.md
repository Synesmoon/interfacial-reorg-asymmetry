# Charge–Solvent Population Exchange Drives Directional Electron-Transfer Reorganization at Aqueous Interfaces

Yun Yang and Gang Fu, Xiamen University

This repository contains the trajectory observables, figure data, numerical
analyses and representative simulation inputs for Figures 1–5, Figures
S1–S18 and Tables S1–S23. The [reference checks](data/reference_checks/README.md)
document differences between the manuscript tables and the underlying records.
The [three-depth analysis](data/three_depths/README.md) distinguishes the
original depth forecast, conditional predictions and work bounds.

## Reproduce the figures

Run these commands from the repository root in a Python 3.11 environment.
The tested package versions are in `requirements.txt`. The analysis runs
on a CPU and reads the supplied data directly.

```bash
python -m pip install -r requirements.txt
python code/three_depths/verify.py
python code/make_figure.py
```

The 23 figure PDFs (Figures 1–5 and S1–S18) appear in `figures/`. The script accepts `--only main`,
`--only si`, `--figures Figure_3 Figure_S9`, `--output PATH`, `--png` and
`--list`. Figure 1a and the Figure 4 inset use archived artwork. Figure S9
uses the supplied isosurface renders. The corresponding scalar fields and
rendering metadata accompany them.

## Find the data

All paths in the table are relative to `data/`. B denotes the bulk-like
environment, I the interface and M the intermediate depth. The interpolation
parameter η also appears as alpha. Energies are in eV and distances in Å
unless a file specifies other units.

| Article or SI | Data and code |
|---|---|
| Figures 1–2, S3–S7 and Tables S2–S4, S6–S7 | `thermodynamics/` contains gap moments, free energies, directed works, dense paths and interval estimates. See also `trajectory/`, `sumrule/si_numbers.json` and `figure_assets/`. |
| Table S5 and reference sampling checks | [reference_checks/](data/reference_checks/README.md) separates the transcribed Tables S5–S7 from independent calculations of cumulants, counts and sampling sensitivity. |
| Figures 3–4, S10–S11, S15–S17 and Table S8 | `trajectory/`, `geometry/`, `population/` and `figure_assets/` cover gap distributions, separation, direct endpoint averages, two-basin populations and Jacobian-corrected profiles. |
| Figure S18 and Tables S13–S15 | `sumrule/` contains population transfer, the third-moment decomposition, partition sensitivity and 200 bootstrap draws per depth. The two-state functions and parameters are in `code/make_figure.py`. |
| Figure 5 and Tables S16–S21, S23 | [three_depths/](data/three_depths/README.md) contains the 4 Å data, reference predictions, independent controls, model calibration, resampling and tests of interpolation and bounds. |
| Figures S1–S2 | `potential_parity/` contains energy pairs for every frame and sampled force components. `parity_stats.csv` uses all frames and all force components. Errors are model minus reference. |
| Figures S8–S9 | `density_validation/` contains matched DFT and model descriptors, the three compressed cube files and the rendered panels for S9. |
| Figures 4, S12–S14 and Tables S1, S9–S12 | `electronic_structure/` contains vacuum tests, model and reference gaps, matched-core comparisons, state energies, singlet excitations and field responses. `three_depths/singlet_pairs.csv` records the S12 selection. |
| Table S22 | The uncertainty summary draws on the thermodynamic, electronic-structure, potential, density and population results above. |

## Recalculate selected analyses

These commands read the distributed data and write to `outputs/`. The
interval-only command reads the saved draws. The last command refits MBAR
for 200 block resamples per depth and takes longer.

```bash
python code/reference_checks.py --boot 200
python code/jacobian_pmf.py
python code/crossover_sumrule.py --summarize-only
python code/crossover_sumrule.py --boot 200
```

For the 4 Å and matched-control calculations, follow the
[recalculation instructions](data/three_depths/README.md#recalculation)
in a writable copy. Those commands replace derived tables in place.
The two versions of the product potential require separate gap offsets.
The reference files in `trajectory/` already include a corrected gap column.

## Scope and reuse

[Simulation inputs](inputs/README.md) include MACE training configurations,
i-PI and PLUMED examples and starting structures. Model weights, complete
coordinate trajectories, training archives, full atomic force archives and
electronic-structure working directories are outside this release.
Contact Gang Fu at gfu@xmu.edu.cn for requests concerning these materials.

The data and derived figures are licensed under [CC BY 4.0](LICENSE).
The scripts are licensed under the [MIT License](code/LICENSE).

Copyright © 2026 Yun Yang, Gang Fu, Xiamen University.
