# Input files

Simulation inputs and the potential checkpoints behind the manuscript. Everything
here is the original file used in production, unmodified apart from renaming.

## potentials/

| file | sha256 | what it is | where it was used |
|---|---|---|---|
| `MACE-ini.model` | `e939ed6e…` | Reactant-state potential, closed-shell OH`^{-}`(aq), charge −1, spin 0 | All production sampling; Fig. S1/S2 panels (a),(c) |
| `MACE-fin-v4-hrex.model` | `75c5f369…` | Product-state potential, triplet OH`^{•}` + e`^{-}` (charge −1, spin 2) and doublet (spin 1) | **The trajectories behind every gap, thermodynamic, population and sum-rule number in the paper.** This is the checkpoint whose hash is recorded in `hrex/manifest.json` |
| `MACE-fin-v5.model` | `d087a791…` | Same state, retrained afterwards with additional data | Fig. S1/S2 panels (b),(d) and the SI parity table (force RMSE 36.59 meV/Å). Not used for production sampling |
| `config-ini.yaml` | | MACE training configuration, reactant | |
| `config-fin.yaml` | | MACE training configuration, product | |

Both configurations use the `MACELES` architecture (`hidden_irreps: 128x0e + 128x1o`,
`r_max: 5.0`), energy/force weights 40/1000 rising to 500/500 in stage two, and
the same E0s. The `.model` files are plain e3nn checkpoints and load with
`mace.calculators.MACECalculator` (MACE 0.3.16).

**Two product-state checkpoints are shipped on purpose.** The production
Hamiltonian-remd campaign ran in October 2026 and used v4; v5 was retrained
afterwards and is the checkpoint evaluated in the parity figures. They are not
interchangeable: on the 428 held-out configurations the energies differ by up to
0.13 eV per frame (0.34 meV/atom) and individual force components by up to
0.48 eV/Å. Reproducing the paper's trajectory-based results requires v4;
reproducing Fig. S1/S2 requires v5.

## hrex/

The Hamiltonian replica-exchange group for ancestor-000 at the bulk-like depth
`B`; the other five groups (ancestor-001/002 × B/I) use the same template.

- `input.xml` — seven replicas at `alpha` = 0.75, 0.8125, 0.875, 0.9375,
  0.96875, 0.984375, 1.0, with `repindex = [1,0,2,3,4,5,6]`; 230,000 steps of
  0.5 fs, NVT with the BAOAB splitting and an SVR thermostat at 330 K,
  exchange attempted every 100 steps.
- `plumed/r00.dat … r06.dat` — one PLUMED input per replica. The depth
  coordinate `d_def` and the selector `cn_sel` are built from 128 soft oxygen
  weights (`ww000`–`ww127`, `exp[-16(cn_i - min_j cn_j)]`); the only restraint is
  `RESTRAINT ARG=d_def AT=7.788850 KAPPA=10.9747`, with PLUMED in
  `ENERGY=kj/mol`.
- `init_r00.xyz … init_r06.xyz` — 383-atom slab (127 H`_2`O + OH`^{-}`) in a
  15.578 × 15.578 × 45.000 Å cell; the file each replica hands to PLUMED.
- `manifest.json` — the campaign record: 330 K, one bead, 0.5 fs, the two model
  hashes, three ancestors and two depths.

Notes:

- `input.xml` initializes from `reseed_frame_rXX.xyz`, the end frames of the
  seed-transport stage. Those frames are not part of this archive; `init_rXX.xyz`
  holds the same composition and cell and is the file the PLUMED force field
  reads.
- Together with the three fixed-`alpha` runs at `alpha` = 0, 0.25 and 0.5 these
  seven replicas make the ten Hamiltonians referred to in the manuscript.

## fixed-alpha/

One example of the fixed-`alpha` endpoint runs (ancestor-000, depth `B`,
`alpha` = 0): `input.xml`, `plumed/plumed.dat`, `init.xyz` and `workers.conf`.
The force weights are 1.0 for `mace-ini` and 0.0 for `mace-fin`, the run is
230,000 steps (115 ps) at 0.5 fs. `workers.conf` is the full model-to-socket
mapping for the two MACE workers.

## structures/

The six equilibrated starting configurations of the campaign,
`ancestor-00{0,1,2}_{B,I}.xyz` — 383 atoms each, with the potential energy,
per-atom forces and stress of the starting point in the comment line.

## What is not here

Training sets, the seed-transport frames, the production trajectories, the CP2K
reference calculations and any checkpoint other than the two potentials above.
