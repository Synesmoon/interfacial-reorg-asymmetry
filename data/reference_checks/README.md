# Reference ensemble checks

The files `reported_S5.csv`, `reported_S6.csv` and `reported_S7.csv` preserve
the rounded values in the manuscript tables. The other CSV files in this
directory are independent checks. Use `python code/reference_checks.py --boot 200`
from the repository root to regenerate the checks in `outputs/reference_checks/`.
They use the trajectory observables and solve the MBAR equations with the
reactant free energy fixed to zero. The archived free energies initialize
the numerical solver. The code verifies the normalization and compares the
solution with the archived reference moments.

## Sampling and directed works

Use `step / 2000` for elapsed time in ps. Some segments restart the time
column. The pair `xyz_path, step` identifies a frame. The path is a source
identifier. Use the supplied `eps` (corrected gap) or `eps_raw` (uncorrected
gap) for analysis. The individual energy columns have lower precision.

The thermodynamic fit in `../thermodynamics/thermo_full.csv` applies
`../trajectory/stationarity_by_run.csv` cuts and uses 412,060 records at B
and 37,550 at I. Table S6 lists 47,420 at B. The B exchange group with
index 002 has additional records between the regular 100-step outputs
through step 90,999. These correlated records affect the relative weight
of that group. Counts represent records and do not measure the number of
independent configurations.

`moments.csv` and `works.csv` compare the archived fit, a common 0.05 ps
cadence at the same cuts, a common 50 ps cut and 0.1 ps cadence, and the
separation analysis pool. The interface-minus-interior reverse work is
1.647, 1.569 and 1.564 eV for the first three choices. Use
`../thermodynamics/lambda_full.csv` for the archived endpoint estimates
(columns lam_F_mean and lam_R_mean). `../geometry/thermo_summary.csv`
describes the separate 0.5 ps sample after 50 ps.

`../thermodynamics/bootstrap_full.csv` provides marginal interval summaries
for each depth. The archived thermodynamic workflow resampled run-specific
5 ps blocks independently by depth after retaining alternate records in
each block. The summaries alone do not recover a joint distribution of
B and I. The population analysis independently resamples groups and their
time blocks at each depth, then aligns the draws by replicate number.

## Fourth cumulant

`kappa4.csv` gives the fourth central moment minus three times the squared
variance, in eV⁴. The n column counts source records at the specified state.
All ten states contribute to each estimate. The two quantiles use 200
block resamples in `kappa4_boot.csv`. Each draw is checked against the
corresponding third cumulants in `../sumrule/boot_B.csv` or `boot_I.csv`.

The recomputation differs from Table S5. At η = 0.96875 in I it gives
−0.490 [−0.885, −0.017] eV⁴. At η = 1 in B it gives
−0.437 [−0.641, +0.087] eV⁴, with an interval spanning zero.
The original S5 resampling records were unavailable for comparison.

## Separation descriptors

The archived population calculation joins the gap and separation tables by
run_id and step. The fixed states at η = 0, 0.25 and 0.5 share a run_id.
The fixed descriptor in the ancestor tables has η = 0.5, so this join
reuses its value at the two lower states. The separate η = 0 table uses
a different run_id convention. A new frame-level analysis should also match
η and identify the coordinate source for each fixed trajectory.

`fixed_weights.csv` gives the total statistical weight of all fixed-state
records at each product-side evaluation point. Holding the gap fit and the
frame pool fixed, this weight bounds the absolute change in the separated
fraction under arbitrary reassignment of their basin labels. It is at most
0.002054 across the five states at B and 0.000996 at I. The bound applies
to populations at these states only. It does not bound changes in
conditional gap moments, integrated works or fits to different frame pools.
