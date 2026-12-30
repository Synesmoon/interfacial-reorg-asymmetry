# Population exchange at three depths

Figure 5 and Tables S16–S21 use the intermediate depth M (4 Å) and two
references, B (7.788850 Å) and I (0.840970 Å). Table S23 uses independent
B and I controls. The references used product potential v4. M and the
controls used v5 with the same reactant potential. Each multistate fit uses
one depth and one potential pair. Energies are in eV, lengths in Å, times
in ps and temperatures in K unless indicated otherwise.

## From trajectory records to observables

- `raw.csv.gz` contains 69,030 records from three ten-state groups at M.
  Divide step by 2000 for time. The production fit retains step ≥ 100000
  and step divisible by 200 (19,530 records at 50–115 ps). The zero-based
  group index is a. The walker index r is nonnegative for exchange trajectories.
  Values −1, −2 and −3 denote the fixed states 0, 0.25 and 0.5. The eta
  column gives the actual Hamiltonian. The raw gap eps is product minus
  reactant. The common restraint bias in kJ/mol cancels from this difference.
- `B_control_gaps.csv.gz` and `I_control_gaps.csv.gz` each contain 7,212
  records at four Hamiltonians sampled every 0.05 ps from 50 to 80 ps.
  `control_moments.csv` gives the variance and third cumulant for Table S23.
- `paired.csv.gz` links gaps to electron descriptors every 0.5 ps by region,
  group, walker and step. M has 2,751 records at seven states. B and I each
  have 732 records at four states. The fields d, rg and dz measure separation,
  radius of gyration and signed axial displacement. The separated basin has
  d > 6 Å. The resultant and mass monitor periodic centering and normalization.
  Depth, temperature and bias are recorded for M. `audit.csv` and `transits.csv`
  summarize sampling and exchange.
- `calibration.tsv` and `offset.json` give 66 matched geometries and the
  selection of 36 positive-η calibration pairs. The mean DFT minus model gap
  is −1.595985 eV. Add this constant to raw v5 gaps for absolute energies.
  The residual_rmse_eV field is the root mean square before centering.
  Reference v4 gaps use −1.546919 eV. `model_comparison.csv` compares
  product energies on 462 geometries.
- `singlet_pairs.csv` identifies the 14 out of 24 pairs used for Figure S12.
  Four mismatched records retain nominal distances for traceability. Use the
  included flag to reproduce the selection.

## Reading the tests

| SI table | Source files and interpretation |
|---|---|
| S16 | `thermo.csv`, `path.csv`, `overlap.csv`, `thermo_stats.csv` and `pop_stats.csv` give ten-state thermodynamics and population response over 0.875–1. |
| S17 | `mid4_forecast.csv` uses only the B and I tables in [sumrule](../sumrule/). Depth interpolation predicts a product population of 0.755 at M. The measured estimate is 0.319. `prediction.csv` distinguishes predictions conditional on a local measurement. |
| S18 | `crossval.csv` gives conditional predictions with simulation groups held out. |
| S19–S20 | `holdout.csv`, `holdout_*.csv` and `*_shared_*.csv` cover the exploratory four-state test. Outer counts at 0.9375 and 1 predict the two inner populations at 0.96875 and 0.984375. All four states share exchange trajectories. |
| S21 | `bounds.csv` compares discrete lower bounds with integrals over the same reweighted profiles. The fractions measure tightness of the bounds. The B and I inputs here come from the reference ten-state fits. |

The suffix `_boot` identifies bootstrap draws. The suffix 10 on thermo or
pop denotes 10 ps blocks in place of 5 ps. Sensitivity files vary windows,
groups or distance thresholds. Effective sample sizes measure weight
concentration. Empty crossings indicate no crossing in the interval.
Infinite G1 denotes an empty separated basin. An effective contrast is
undefined for zero population change.

The B and I profile files use the four common states. The M profile uses
seven product-side states. `jacobian_profile.csv` and `jacobian_basins.csv`
use the slab reference of Section VII K. In the interpolation test, L and U
refer to the inner populations and R and F to works in eV. Errors are
predictions minus estimates. The work integrals retain the weights η and
1 − η on the restricted interval. Bootstrap resampling uses half-count
regularization for the outer counts.

## Recalculation

Run these commands from the repository root **in a writable copy**.
The analysis replaces derived files in this directory. The first command
rebuilds the original forecast without reading M. Run `python code/three_depths/verify.py` without `--write` to check the distributed results without modifying them.

```bash
python code/three_depths/forecast.py
python code/three_depths/analyse.py full
python code/three_depths/analyse.py pop
python code/three_depths/population_test.py
python code/three_depths/jacobian.py
python code/three_depths/bounds.py
python code/three_depths/verify.py --write
```
