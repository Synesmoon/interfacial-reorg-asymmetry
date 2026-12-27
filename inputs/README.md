# Input files

Representative simulation inputs for the reference and three-depth calculations.
The paper uses η for the interpolation parameter called alpha in these files.
Worker paths are relative to the example directories. The analysis scripts read
the archived observables directly and do not run the simulations.

## potentials/

| file | what it is |
|---|---|
| `config-ini.yaml` | MACE training configuration, reactant-state potential |
| `config-fin.yaml` | MACE training configuration, product-state potential |

The two configurations describe the reactant and product potentials.
Both use MACELES with `hidden_irreps: 128x0e + 128x1o` and `r_max: 5.0`.
The initial energy and force weights are 40 and 1000. Stage two uses 500
for both. Trained checkpoints are available from the corresponding author
on request.

## hrex/

This example covers a continuation of reference group 000 at B.
The other groups use their own starting configurations and restraint depths.

- `input.xml` specifies seven replicas at η = 0.75, 0.8125, 0.875, 0.9375,
  0.96875, 0.984375 and 1. The input covers steps 180,000 to 230,000 with
  a 0.5 fs step. Exchange attempts occur every 100 steps. The NVT dynamics
  use BAOAB splitting and an SVR thermostat at 330 K.
- `plumed/r00.dat` through `plumed/r06.dat` define the defect depth from
  soft oxygen weights and apply the depth restraint at 7.788850 Å.
- `init_r00.xyz` through `init_r06.xyz` provide the PLUMED structures.
  Each slab contains 127 water molecules and one hydroxide ion in a
  15.578 × 15.578 × 45.000 Å cell.
- The separate `reseed_frame_rXX.xyz` files used for i-PI initialization
  are outside this release. The seven exchange states and three fixed
  states at η = 0, 0.25 and 0.5 form the ten-state schedule.

## fixed-alpha/

The example for reference group 000 at B and η = 0 contains `input.xml`,
`plumed/plumed.dat`, `init.xyz` and `workers.conf`. The force weights are
1.0 for `mace-ini` and 0.0 for `mace-fin`. The run spans 230,000 steps
(115 ps). The worker configuration maps each potential to its socket.

## structures/

The six equilibrated starting configurations of the campaign,
`ancestor-00{0,1,2}_{B,I}.xyz` — 383 atoms each, with the potential energy,
per-atom forces and stress of the starting point in the comment line.

## three_depths/

These examples use the updated product potential. Each directory contains an
i-PI XML input, the corresponding PLUMED restraints and starting coordinates.
The M simulations at 4 Å have the same ten-state schedule as the reference
simulations. `M_fixed/` shows the η = 0 state and `M_hrex/` the seven exchange
states. Both run for 230,000 steps (115 ps). The independent `B_control/` and
`I_control/` groups sample η = 0.9375, 0.96875, 0.984375 and 1 for 160,000 steps
(80 ps). See [the analysis notes](../data/three_depths/README.md) for the
model-specific gap correction and production windows.

## Scope

The training data, complete MD trajectories, electronic-structure working
directories and trained model weights are outside this release. Running a new
simulation also requires compatible i-PI, PLUMED and potential workers, the
corresponding weights, and any missing seed frames.
