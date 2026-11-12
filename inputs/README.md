# Input files

Simulation inputs and the potential checkpoints behind the manuscript. Every
file is the original used in production, unmodified apart from renaming.

## potentials/

| file | what it is |
|---|---|
| `MACE-ini.model` | Reactant-state potential, closed-shell OH`^{-}`(aq), charge −1, spin 0 |
| `MACE-fin.model` | Product-state potential, triplet OH`^{•}` + e`^{-}` (charge −1, spin 2) and doublet (spin 1) |
| `config-ini.yaml` | MACE training configuration, reactant |
| `config-fin.yaml` | MACE training configuration, product |

Both potentials use the `MACELES` architecture (`hidden_irreps: 128x0e + 128x1o`,
`r_max: 5.0`), energy and force weights 40 and 1000 rising to 500 and 500 in
stage two, and the same reference energies. The `.model` files are plain e3nn
checkpoints and load with `mace.calculators.MACECalculator` (MACE 0.3.16):

```python
from mace.calculators import MACECalculator
calc = MACECalculator(model_paths=["MACE-fin.model"], device="cpu",
                      default_dtype="float64")
```

## hrex/

The Hamiltonian replica-exchange group for ancestor-000 at the bulk-like depth
`B`; the other five groups (ancestor-001/002 × B/I) use the same template with
their own seeds.

- `input.xml` — seven replicas at `alpha` = 0.75, 0.8125, 0.875, 0.9375,
  0.96875, 0.984375, 1.0, with `repindex = [1,0,2,3,4,5,6]`; 230,000 steps of
  0.5 fs, NVT with the BAOAB splitting and an SVR thermostat at 330 K, exchange
  attempted every 100 steps.
- `plumed/r00.dat … r06.dat` — one PLUMED input per replica. The depth
  coordinate `d_def` and the selector `cn_sel` are built from 128 soft oxygen
  weights (`ww000`–`ww127`, `exp[-16(cn_i - min_j cn_j)]`); the only restraint is
  `RESTRAINT ARG=d_def AT=7.788850 KAPPA=10.9747`, with PLUMED in
  `ENERGY=kj/mol`.
- `init_r00.xyz … init_r06.xyz` — 383-atom slab (127 H`_2`O + OH`^{-}`) in a
  15.578 × 15.578 × 45.000 Å cell; the file each replica hands to PLUMED.
- `manifest.json` — the campaign record: 330 K, one bead, 0.5 fs, three
  ancestors, two depths, and the SHA-256 of both potentials.

Two notes on running these:

- `input.xml` initializes from `reseed_frame_rXX.xyz`, the end frames of the
  seed-transport stage. Those frames are not part of this archive;
  `init_rXX.xyz` holds the same composition and cell and is the file the PLUMED
  force field reads.
- The seven replicas together with the three fixed-`alpha` runs at `alpha` = 0,
  0.25 and 0.5 make the ten Hamiltonians referred to in the manuscript.

## fixed-alpha/

One example of the fixed-`alpha` endpoint runs (ancestor-000, depth `B`,
`alpha` = 0): `input.xml`, `plumed/plumed.dat`, `init.xyz` and `workers.conf`.
The force weights are 1.0 for `mace-ini` and 0.0 for `mace-fin`, and the run is
230,000 steps (115 ps) at 0.5 fs. `workers.conf` is the full model-to-socket
mapping for the two MACE workers.

## structures/

The six equilibrated starting configurations of the campaign,
`ancestor-00{0,1,2}_{B,I}.xyz` — 383 atoms each, with the potential energy,
per-atom forces and stress of the starting point in the comment line.

## What is not here

Training sets, the seed-transport frames, the production trajectories, the CP2K
reference calculations and any checkpoint other than the two potentials above.
