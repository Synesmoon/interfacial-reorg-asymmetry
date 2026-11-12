# Charge Relocation Amplifies Interfacial Reorganization Asymmetry — data package

Figure-level data for the manuscript *Charge Relocation Amplifies Interfacial
Reorganization Asymmetry* (Yun Yang, Gang Fu; Xiamen University).

This repository supports the four main-text figures, the seventeen Supporting
Information figures (S1–S17) and Tables S1–S13. It contains the simulation
inputs, the potential checkpoints, and the frozen analysis outputs of those
figures; it is **not** a full archive of the MD/DFT production runs.

## Contents

| Path | Files | Size | Purpose |
|---|---:|---:|---|
| `data/thermodynamics/` | 10 | 127 kB | Per-state gap moments, free energies, directed works, dense path, interval decomposition, identity checks. Fig. 1–2, Fig. S3–S7, Tables S1–S5 |
| `data/trajectory/` | 10 | 15 MB | Per-frame gaps, truncation, per-state intervals, OH–electron geometric descriptors. Fig. 3a, Fig. 4a, Fig. S10/S11 |
| `data/geometry/` | 3 | 33 kB | Direct endpoint averages, overlap matrix and spectral gaps. Table S6 |
| `data/density_validation/` | 1 | 155 kB | Density model against DFT, configuration by configuration. Fig. S8/S9 |
| `data/population/` | 7 | 320 kB | Separation free-energy surfaces, compact–separated populations, bootstrap, sum-rule closure. Fig. 3b, Fig. S15–S17 |
| `data/sumrule/` | 10 | 985 kB | Population-transfer sum rule, mixing third moment, binning dependence, frozen SI values. Table S3, S11–S13 |
| `data/electronic_structure/` | 8 | 124 kB | DFT/model gaps, low-η validation, matched core, singlet–triplet, finite field, state decomposition. Fig. 4b, Fig. S12/S13, Table S7–S10 |
| `data/potential_parity/` | 9 | 10 MB | Energy and force parity of the two potentials. Fig. S1/S2 |
| `data/figure_assets/` | 2 | 2.1 MB | Input artwork for the Fig. 1a schematic and the Fig. 4b spin-density inset |
| `inputs/` | 32 | 35 MB | Potential checkpoints, training configurations, HREX and fixed-`\alpha` i-PI/PLUMED inputs, starting structures. See `inputs/README.md` |
| `code/` | 3 | 126 kB | `make_figures.py`, `variance_decomposition.py`, `crossover_sumrule.py` |

`manifest.json` lists every file with its purpose, byte count, SHA-256 and the
absolute path it was copied from in the original project tree.

## Potential parity data (Fig. S1/S2)

The two potentials were evaluated on four frozen extxyz archives: the reactant
potential on 6,478 training and 431 held-out configurations, the product
potential on 26,651 training and 428 held-out configurations. Each archive
carries the reference energy in its comment line and the reference and
predicted force of every atom in columns 5–7 and 8–10.

Those archives total 1.38 GB, which exceeds what a Git repository can hold, so
they are replaced here by two derived tables per evaluation:

- `parity_frames_{train,validation}.csv` — one row per frame: atom count,
  reference and predicted energy per atom, the energy error in meV/atom, and
  the force RMSE, MAE and bias of that frame in meV/Å. This is exactly the
  data behind every point of Fig. S1.
- `parity_forces_sample_{train,validation}.csv` — a uniform 1/*n* sample of
  force components (about 10^5 per panel), reference against predicted, which
  reproduces the scatter clouds of Fig. S2.

`parity_stats.csv` holds the panel statistics computed over **all** frames and
all force components, not over the sample:

| State | Set | Frames | Atoms | Energy bias | Scatter | Force RMSE | Force MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| reactant | training | 6,478 | 1,710,822 | −0.03 | 2.75 | 12.09 | 7.79 |
| reactant | held-out | 431 | 165,073 | +1.88 | 0.22 | 15.84 | 9.22 |
| product | training | 26,651 | 7,087,856 | +0.16 | 3.90 | 42.11 | 20.47 |
| product | held-out | 428 | 163,924 | +6.04 | 0.49 | 36.59 | 15.29 |

Energy values in meV/atom, force values in meV/Å. These reproduce the numbers
quoted in the SI to better than 0.1 %.

The full per-atom force archives are available from the corresponding author
on request.

## Code

The three scripts are the unmodified files that produced the figures and
tables; they keep their original absolute paths and read from the project
tree, not from this repository. To use them, map the files listed in
`manifest.json` back to those paths, or point the data root at this
repository.

## Integrity

Verify the package with

```bash
sha256sum -c checksums.sha256
```

## License

The data in `data/`, and the figures derived from it, are released under the
Creative Commons Attribution 4.0 International License (CC BY 4.0); see
`LICENSE`. The scripts in `code/` are released under the MIT License; see
`code/LICENSE`.

Copyright (c) 2026 Yun Yang, Gang Fu, Xiamen University.

## Contact

Gang Fu, College of Chemistry and Chemical Engineering, Xiamen University —
gfu@xmu.edu.cn
