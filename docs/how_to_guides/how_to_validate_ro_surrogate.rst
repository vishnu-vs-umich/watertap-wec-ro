Validate the RO surrogate against WaterTAP
==========================================

This validation compares the production runtime RO surrogate in
``data/surrogates/ro_surrogate.json`` with independent solves of the full
WaterTAP ``ReverseOsmosis0D`` model. It does not modify the trained artifact,
training data, or model. WaterTAP initialization failures and solver failures
are recorded as failures; they are never interpreted as zero permeate flow.

Run the default validation grid from the repository root:

.. code-block:: console

    python scripts/validate_ro_surrogate.py

The default grid uses 700 m² membrane area, pump-off cases below the configured
10 kW minimum load, dense pump-power samples from 20 to 70 kW, and representative
points through the artifact's serialized training bounds. It also samples
105--115 kW at 1 kW increments and 106.8/106.9 kW around the observed solve
transition. Points below 30 kW are marked as extrapolation. Points at 700 m²
are checked against the exact training pairs, not just the input bounding box.
Within each membrane area, WaterTAP points are solved from high to low pump
power, using the last successful solution as the next initialization seed.
Failed attempts do not replace the last successful seed; each requested point
still receives its own recorded status and error.

For an explicitly modified, diagnostic WaterTAP configuration, use:

.. code-block:: console

    python scripts/validate_ro_surrogate.py --relax-outlet-flux-bound

This lowers only the outlet (x=1) water-flux lower bound from 1e-4 to 1e-7
kg/m²/s; the inlet water flux, salt flux, recovery bounds, and production model
remain unchanged. The positive floor avoids division by zero in WaterTAP's
concentration-polarization equation. The floor is a numerical choice, not a
measured physical threshold. The CSV records the mode, actual bound, and solved
outlet flux; the summary and plot titles identify the modified configuration.
By default, its output is written separately to
``results/ro_surrogate_validation_relaxed_flux/``. Runs without the flag retain
the original WaterTAP bounds. Do not equate results from the relaxed model with
solutions to the unmodified model.

To also investigate low water recovery, add the second flag:

.. code-block:: console

    python scripts/validate_ro_surrogate.py --relax-outlet-flux-bound --relax-water-recovery-bound

This additional diagnostic lowers only the water mass-recovery bound from
0.01 to 1e-4. The salt-recovery and rejection bounds remain unchanged. The CSV
records the bound and solved water mass recovery; the summary and plot titles
identify both relaxations. Results are saved by default to
``results/ro_surrogate_validation_relaxed_flux_recovery/``, separately from
both other modes. These are solutions of a modified model, not verification
that the relaxed bounds are physically appropriate.

Optionally append operating points from a coupled-run CSV. The file must contain
``p_pump_kw`` or ``pump_power_kw``; ``membrane_area_m2`` is optional and defaults
to 700 m²:

.. code-block:: console

    python scripts/validate_ro_surrogate.py --points-csv results/coupled_pump_points.csv

Outputs are written to ``results/ro_surrogate_validation/`` by default:

* ``ro_surrogate_validation.csv`` — inputs, extrapolation/training-pair labels,
  WaterTAP and runtime-surrogate values, solver outcomes, failure details,
  errors, membrane-side pressure/osmotic-pressure quantities, local flux
  diagnostics, and mixed-permeate NaCl concentration.
* ``ro_surrogate_validation_comparison.png`` — feed-pressure and permeate-flow
  comparisons against pump power.
* ``ro_surrogate_validation_errors.png`` — signed pressure and flow errors.
* ``ro_surrogate_validation_summary.json`` — artifact bounds and settings,
  data provenance findings, status counts, error metrics, and proposed
  acceptance criteria.

The validation uses the current truth-runner conditions: 35 g/L feed salinity,
298.15 K, pump efficiency 0.80, 17 kg/s fixed feed mass flow, atmospheric
permeate pressure, and calculated concentration polarization, mass transfer,
and pressure drop. The historical settings and backend used to produce the
stored training data are not recorded, so equivalence cannot be confirmed.
The runner's nominal-pressure argument is not used by its WaterTAP backend;
the inlet pressure is computed from pump power, efficiency, and fixed feed
flow, then capped at 75 bar.

The active artifact stores pump-power bounds of 30--175 kW and membrane-area
bounds of 400--1000 m². Its training data contains discrete membrane areas;
700 m² lies inside the bounding box but is not one of its exact area levels.
The persisted dataset has no status/provenance columns. Its zero-flow rows
cannot be distinguished retrospectively between legitimate no-production
conditions and failures that the legacy data generator represented as zero.
The legacy runner catches initialization exceptions and nonoptimal terminations
and returns zero flow, zero pressure, and zero recovery in both cases. This
validation script bypasses that ambiguous result path and captures each stage
explicitly. It never uses the analytical fallback.

Numerical and product-quality checks
------------------------------------

After an optimal solve, the script checks the water- and NaCl-flux transport
equations at the inlet (x=0) and outlet (x=1). For each, the CSV records the
flux, equation right-hand side, signed residual, limit, and pass/fail. Values
are in kg/m²/s. The provisional diagnostic limit is
``1e-12 + 0.01 * max(abs(flux), abs(equation_rhs))``. Non-finite values are
rejected. This check covers four local transport equations, not every model
constraint, and does not establish physical or experimental validity.

A solver-optimal case that fails the check is marked ``flux_residual_failure``:
its solver termination and raw values remain in the CSV for diagnosis, but
they are not valid reference results. It is excluded from comparison metrics
and continuation seeds and is marked as a failure in the plots. A failed
solve or check is not evidence of zero production.

The script reports mixed-permeate NaCl in mg/L without a quality pass/fail
classification because no project-specific limit has been selected. Values
from rejected solutions are diagnostic only. NaCl is not a complete measure
of dissolved solids or drinking-water safety. For context, the US EPA's
`secondary drinking-water guidance
<https://www.epa.gov/sdwa/secondary-drinking-water-standards-guidance-nuisance-chemicals>`_
lists 500 mg/L for total dissolved solids and 250 mg/L for chloride; these are
non-enforceable federal aesthetic guidelines, not NaCl limits or proof of
potability. The project must choose an appropriate product specification.

Validation run findings
-----------------------

The earlier 43-point default-bound warm-started run produced 14 successful production solves, 28
initialization failures, and one intentional pump-off case. Converged points
span 106.9--115 kW and 130--175 kW; initialization succeeded at 106.9 kW but
failed at 106.8 kW. The failed lower-pressure cases do not establish no
production. A separate cold-start solve without initialization was infeasible
at representative 30--110 kW points, so its partial variable values were not
used as WaterTAP results. The 106.9 and 107 kW results from this earlier,
default-tolerance run were not accepted by the later strict original-bound
investigation below; they should not be used as reference points.

Across the 14 successful in-bounds points, pressure MAE was 23.68 bar (95th
percentile 32.79 bar; maximum 32.83 bar), flow MAE was 4.50 m³/h, and recovery
MAE was 0.076. One of 14 positive-flow points met the provisional flow-error
tolerance. No converged near-zero-flow WaterTAP point was available, so
near-zero absolute errors and production/no-production agreement at onset
remain unresolved. Failed points where the surrogate predicts positive flow
are reported separately (12 such points); for example, at 100 kW it predicts
2.03 m³/h while WaterTAP initialization fails. These are unresolved, not
confirmed false positives.

The 48-point relaxed-outlet-bound run produced 26 successful production solves,
21 initialization failures and one intentional pump-off case. The lowest
converged point was 62 kW (0.647 m³/h); 60 kW still failed. In a separate
diagnostic at 60 kW, the model's 0.01 minimum water-recovery bound was active;
this is not proof of no production. At sampled points from 65 to 115 kW, probe
results with outlet flux lower bounds of 1e-7 and 1e-8 kg/m²/s agreed to
numerical precision. This is a limited sensitivity check, not a validation of
the relaxed model at all operating conditions.

For these 26 successful points, the relaxed-model pressure MAE was 28.14 bar,
flow MAE 3.92 m³/h, and one point met the positive-flow tolerance. At 70 kW the
relaxed model predicted 1.83 m³/h while the surrogate predicted zero; no
near-zero WaterTAP cases converged. These comparisons do not validate the
surrogate against the original bounded model or experimental measurements.

In the refreshed 50-point run with both diagnostic relaxations and the flux
checks enabled, 28 production points passed the checks, 20 failed
initialization, one was pump-off, and the 59 kW solver-optimal point failed
the outlet salt-flux check. The lowest accepted point was 60 kW, with
0.479 m³/h modeled water flow and 3071 mg/L modeled mixed-permeate NaCl
(quality unassessed). A failed initialization is not a confirmed
zero-production case. At 59 kW, the raw outlet water flux was only about
2.7 times its diagnostic lower bound and the local net driving pressure was
approximately 0.00065 bar, so the rejected point also needs further
bound-sensitivity and physical-model investigation.

A separate probe using water-recovery lower bounds of 1e-4 and 1e-6 produced
the same 60--65 kW flows to numerical precision and differed by less than
1e-6 m³/h at 59 kW. This limited check does not establish validity elsewhere.
The 28 accepted points have pressure MAE 28.12 bar and flow MAE 3.67 m³/h;
the unchanged surrogate remains unacceptable under the provisional tolerances.

Salt-flux and solver-tolerance investigation
--------------------------------------------

The reported solver-optimal status does not by itself establish accurate
constraint satisfaction. At 59 kW with the two diagnostic relaxations above,
the outlet salt flux was approximately 1.00e-8 kg/m²/s, at its unchanged
lower bound, while the salt-transport equation's concentration-gradient
right-hand side was approximately 1.39e-9 kg/m²/s. The equation residual was
approximately 8.6e-9 kg/m²/s, large relative to the flux. With stricter solver
constraint tolerances the same case terminated infeasible. Consequently, the
59 kW point previously recorded as successful is not a trustworthy reference
without an additional residual check.

In a separate diagnostic, lowering the outlet water-flux bound to 1e-9 kg/m²/s
and outlet salt-flux bound to zero gave a 59 kW solution with an outlet salt
flux of approximately 1.41e-9 kg/m²/s and a negligible salt-equation residual,
including under stricter tolerances. It is still a modified model, not an
experimentally validated operating point. At 58.8 kW the outlet permeate salt
concentration exceeded the feed-interface concentration, giving a negative
salt-transport right-hand side; a nonnegative salt flux cannot satisfy that
equation exactly. The default-tolerance solver nevertheless reported optimal
with a non-negligible relative residual, whereas the stricter solve terminated
infeasible. The concentration-polarization equation divides by water flux, so
setting its bound to zero would also introduce a singularity.

At 59 kW, the mixed permeate's modeled NaCl concentration was approximately
3.44 kg/m³ in the more tightly solved diagnostic case. The water mass flow
reported in the CSV is not by itself proof of potable or fresh product water;
product quality needs its own specification. The 0D model approximates flux
using inlet and outlet values, so its adequacy near this steep transition
requires further assessment. A two-dimensional sensitivity probe of the flux
bounds and further numerical and physical checks should precede any decision
to adopt modified bounds or use low-power results for surrogate training.
Earlier default-bound and relaxed-outlet-only results above predate the new
checks; rerun those modes before treating their listed successes as checked.

Low-power operating-envelope investigation
------------------------------------------

A separate strict-continuation probe at 700 m² used the current runner's
17 kg/s feed, nominal 35 g/L salinity setting, 298.15 K, 0.8 pump efficiency,
and 1.01325 bar permeate pressure. It initialized the highest-power case in
each series and then solved descending powers from the last accepted state.
The final solves used IPOPT ``tol=1e-10`` and ``constr_viol_tol=1e-12``.
Accepted means optimal termination plus the four local flux checks above; the
probe also recorded concentration-polarization and permeate-production
residuals and scanned constraints and variable bounds at an absolute 1e-7
in their stored units. That scan is supplementary, not a universal
dimensionless error test. Results and settings are in
``results/ro_low_power_investigation/strict_continuation_sensitivity.csv`` and
``results/ro_low_power_investigation/method.json``. To reproduce them from
the repository root:

.. code-block:: console

    python scripts/diagnose_ro_low_power.py

The probe overwrites those two diagnostic output files; it does not modify
the production surrogate or its training data.

* **Original bounds:** All sampled points from 107.05 through 175 kW passed
  the checks, including 108, 110, 115--155 in 5 kW steps, 159, 159.375,
  160, and 175 kW. At 107.05 kW the outlet water flux was
  1.0021e-4 kg/m²/s, only 0.21% above its 1e-4 bound. At 107 and 106.9 kW,
  the strict solves terminated locally infeasible. In the relaxed-bound
  model the corresponding outlet fluxes were 9.989e-5 and
  9.926e-5 kg/m²/s, below the original bound. These observations identify
  the bound as a likely cause of the original model's numerical cutoff; they
  do not prove a global infeasibility or a physical production threshold.
* **Provisional numerical reference region:** For this exact configuration,
  use the checked original-bound sample points at 108--159.375 kW as a
  conservative starting region; 108 kW provides some margin above the
  observed cutoff. Only the sampled points have been checked, not every
  intermediate input. At 159.375 kW the runner reaches its 75 bar pressure
  cap; the 160 and 175 kW cases have the same modeled feed pressure and
  flow. Power above the cap is therefore not independently resolved as
  additional RO operating power by this model. This region is neither an
  experimentally validated physical envelope nor a water-quality approval.
* **Relaxed-bound sensitivity:** With the existing diagnostic bounds
  (outlet water 1e-7, outlet salt 1e-8 kg/m²/s, water mass recovery 1e-4),
  59.5 kW passed but 59.3 kW did not. Lowering only the water floor to 1e-9
  did not make 59.3 kW solve; lowering only the salt floor to zero allowed
  59.2 kW but not 59.1 kW. Lowering both floors allowed 58.95 kW but not
  58.9 kW. The separate changes show that both flux bounds limit this
  transition. They are numerical sensitivity experiments, not approved
  changes to the production model.
* **Near the relaxed transition:** At 58.95 kW with both lower floors, mixed
  water flow was approximately 0.412 m³/h, mixed-permeate NaCl was about
  3458 mg/L, and outlet net driving pressure was only 2.38e-5 bar. The
  inlet water flux was about 32,700 times the outlet flux. The 0D model
  estimates mixed production using its inlet/outlet average; this steep
  spatial variation makes a higher-resolution model comparison important.
  At 58.9 kW, the failed solver iterate had outlet permeate NaCl greater
  than feed-interface NaCl, so its salt-transport right-hand side was
  negative while the salt-flux bound was nonnegative. This is diagnostic
  evidence from a failed iterate, not a valid solution or proof of zero
  production.

The 20 kW coupled-system minimum remains unresolved: strict solves at 20 kW
did not converge and the surrogate's training bounds start at 30 kW. Do not
infer no flow, potable water, or a startup threshold from those failures.
Before using lower-power WaterTAP points for retraining, investigate 1D model
sensitivity, formulation and numerical behavior near zero local flux, and a
project-specific product-quality requirement. Pressure here is RO feed
pressure, not accumulator pressure.

The serialized SEC model has non-finite RBF weights and the runtime surrogate
returns NaN for SEC. SEC agreement cannot be evaluated from the active artifact.
Overall, the available comparison does not meet the proposed tolerances and is
not sufficient to validate the surrogate, even against this WaterTAP setup.

The script reports provisional engineering tolerances for surrogate agreement
with this configured WaterTAP model: feed-pressure MAE no greater than 2 bar and
95th-percentile absolute error no greater than 5 bar; near-zero-flow absolute
error no greater than 0.1 m³/h; positive-flow error no greater than the larger
of 0.5 m³/h or 10% of WaterTAP flow; at least 95% production-class agreement
and no meaningful false-positive flow. These thresholds should be reviewed
against the intended operating envelope. Agreement with WaterTAP is not
experimental validation of the model or desalination system.

Building the offline 700 m² candidate
-------------------------------------

From the repository root:

.. code-block:: console

    python scripts/build_ro_candidate.py

The command writes to a new ``results/ro_candidate_700m2/`` directory. For a
repeat run, pass ``--output-dir`` with a path that does not already exist.
It reserves 22 training powers and 22 distinct holdout powers up front over
the checked original-bound region (108--159.375 kW). Each split has its own
descending WaterTAP sweep. A failed continuation solve is retried once from
cold initialization at the same strict solver tolerances; the CSV preserves
the original failure details. A point that still fails the solve or checks
is not replaced or treated as zero. If either split contains such a point,
the command saves the reference CSVs and stops before fitting.

``training_reference.csv`` and ``holdout_reference.csv`` include solve status,
local flux checks, product NaCl (report only), and both flow definitions.
The offline ``ro_candidate.json`` interpolates the training flows linearly at
700 m². It uses the shared WaterTAP feed-pressure calculation, computes SEC
from shaft power and H2O-equivalent flow, and computes recovery using true
mixed-permeate volumetric flow divided by feed volumetric flow. Keeping both
flow definitions matches the original reference without treating the
water-mass-based flow as the total solution volume. The candidate rejects
other areas and powers outside its range.

The command reloads the saved candidate and compares it and the unchanged
legacy RBF on the same holdout (``holdout_comparison.csv`` and
``holdout_summary.json``). The original offline artifact is not deployed.
These are positive-production checks only: startup, zero-flow behavior,
20 kW operation, and physical or product-quality validity are not established.

The reference run accepted all 44 cases, including one holdout point that
passed on cold retry. Across the 22 holdout points, candidate flow MAE was
0.00136 m³/h (maximum absolute error 0.00323 m³/h), versus 3.09 m³/h for the
production RBF. The candidate matched feed pressure exactly by construction;
production pressure MAE was 13.76 bar on the same points. All 22 candidate
flow estimates met the provisional positive-flow tolerance, compared with
5 of 22 for the production RBF.

Pressure-cap extension and baseline replay
------------------------------------------

The baseline SEA-Stack trace (700 m², no accumulator) reaches 160 kW,
slightly above the original offline candidate's upper limit. Keep the
original candidate and generate the extension separately:

.. code-block:: console

    python scripts/build_ro_candidate.py --check-pressure-cap --output-dir results/ro_candidate_700m2_cap
    python scripts/replay_ro_candidate.py path/to/sea_stack_trace.csv results/ro_candidate_700m2/ro_candidate.json results/ro_candidate_700m2_cap/ro_candidate.json --output results/ro_candidate_700m2_cap/baseline_replay.json

The extended fit adds one checked training point at 160.25 kW and three
separate WaterTAP holdout points at 159.5, 159.75 and 160 kW. All three
operate at the model's 75 bar inlet cap; they check behavior on that plateau,
not three distinct feed pressures. The candidate passes all 25
positive-production holdout points (permeate flow MAE 0.00120 m³/h), but is
still unsupported below 108 kW. The power input above the cap is still used
as delivered shaft power for SEC; no claim is made about the mechanism
absorbing power above the cap.

The replay reads the controller's pump-on state and weights each left
sample by the time until the next timestamp. On the same baseline the
extended candidate covers 204.06 of 412.58 pump-on seconds (49.46%, up from
13.97%) and 72.22% of pump-on shaft energy (up from 17.72%). No pump-on
time remains above the range, but 208.52 seconds remain below it. The new
in-range water subtotals are 1.180 m³ for the candidate and 1.014 m³ for the
production surrogate; neither is a whole-run estimate. A separate
accumulator trace is needed before drawing any storage conclusions.

Spatial low-power probe
-----------------------

.. code-block:: console

    python scripts/diagnose_ro_spatial.py --output results/ro_spatial_probe.csv

The probe uses 10- and 20-element backward finite-difference WaterTAP 1D
meshes at the same feed conditions, geometry and permeabilities as the 0D
reference. It first checks original bounds. The 1D unit's total pressure-drop
floor is -10 bar, while the matched 0D setting already predicts about 20--24
bar of loss. Separate diagnostics allow a larger total pressure drop, then
also lower all local water and salt flux floors and the water recovery floor.
These are sensitivity runs, not a production configuration. The script
checks both transport equations at every flux location and excludes failed
solves/checks from continuation seeds. Neither a failed solve nor a positive
flux floor is evidence of genuine zero production. Pump-off in the replay is
a controller state; it is not inferred from these solver outcomes.

With the original 1D bounds, initialization failed at both 108 and 160 kW
on both meshes. When only the pressure-drop floor was relaxed, both
meshes passed the numerical checks at 105 kW and predicted positive
H2O-equivalent flow (5.43 and 5.77 m³/h), with pressure losses of about
24 bar. That is positive production in a diagnostic model, not a new
training reference. At 108 kW the same meshes predict 6.18 and 6.53 m³/h,
compared with 9.61 m³/h from the original 0D reference. The mesh dependence
and 0D/1D difference do not support splicing the two models. At the sampled
powers of 100 kW and below (including 32 and 20 kW), neither diagnostic
configuration produced a checked solution. In this range the running
membrane's production remains unknown, not a confirmed zero. The offline
candidate's lower limit remains 108 kW.

SEA-Stack low-power assumption audit
------------------------------------

The archived accumulator comparison used the same 700 m² area, 1.5 m / 12 s
sea state, seed 42, and nominal 600 s horizon as the baseline trace.
Its saved case YAML files differ only at the accumulator switch; stored
wave inputs are identical. The archived no-accumulator case matches the
baseline at every saved timestamp for pump power, pressure, permeate,
recovery, and WEC angular velocity.

SEA-Stack passes pump power and area to the production surrogate. Its
reported RO pressure, permeate and recovery come from that surrogate, not
independent hydraulic states. The optional hydraulic torque approximation
is disabled in the matched cases. Accumulator charge and discharge flows
describe storage; neither is RO membrane feed flow. There is no separately
resolved RO feed flow or feed-to-retentate pressure drop to validate the
WaterTAP assumptions against.

Below 108 kW, the median feed-flow proxy (surrogate water-equivalent
permeate divided by volumetric recovery) was about 16.56 L/s for both runs,
close to WaterTAP's modeled 16.64 L/s at 17 kg/s. The proxy was defined for
only 96.02 of 208.52 low-power seconds in the baseline and 100.82 of
228.10 seconds with storage. It is derived from surrogate outputs, not
independent evidence for fixed feed. At the baseline low-power points the
WaterTAP pressure prescription gives 15.06--50.81 bar, whereas the production
surrogate reports 0--18.66 bar. That difference is between model outputs,
not an error against measured pressure. Checking the fixed-feed assumption
and modeled channel losses requires an independent pump operating curve
and RO feed-flow, inlet-pressure and retentate-pressure data at low power.

The matched accumulator replay covered 239.60 pump-on seconds (51.23%)
and 72.79% of delivered pump energy; 228.10 pump-on seconds remain below
108 kW. It uses positive delivered power as pump-on because the archived
accumulator export has no controller pump flag. The in-range candidate
subtotals are not whole-run water production and cannot establish a
storage benefit. The replay does not change the controller or substitute
the candidate during a coupled run.

To reproduce the export and compare both traces offline, pass the baseline
trace CSV, its source diagnostics, the matched no-accumulator diagnostics,
and the accumulator diagnostics, in that order:

.. code-block:: console

    python scripts/audit_seastack_ro_trace.py baseline_trace.csv source_diagnostics.csv matched_baseline_diagnostics.csv accumulator_diagnostics.csv results/ro_candidate_700m2_cap/ro_candidate.json --output-dir results/ro_seastack_assumption_audit

Public pump references for sensitivity analysis
-----------------------------------------------

No pump has been selected for SEA-Stack. These references describe commercial
pumps near the WaterTAP feed-flow scale (about 60 m³/h), not the installed
equipment or measurements of this system:

* The `FEDCO MSD catalog
  <https://www.fedco-usa.com/hubfs/FEDCO_July_2021/docs/2020-Product-Catalog.pdf?hsLang=en>`_
  (pp. 6--7) shows maximum-performance envelopes for the multistage
  centrifugal series at 2,950 and 3,550 rpm. The MSD-70 nominal-speed flow
  range is 35--98 m³/h. The envelope is a screening reference; a selected stage
  count and speed-dependent head and efficiency curves are needed for a
  pump/system operating-point calculation.
* The `Cat Pumps R-series datasheet
  <https://www.catpumps.com/sites/default/files/2024-12/152R060_K.pdf>`_
  (p. 1) gives the positive-displacement 152R080 nominal flow of 45.4 m³/h
  at 355 rpm and maximum pressure of 83 bar; the 152R100 standard point is
  54.5 m³/h at 270 rpm and a maximum of 69 bar. The 152R100 alternate
  specification lists 63.6 m³/h at 314 rpm under optimum inlet conditions,
  still with a 69 bar maximum. These are rated or limiting values, not
  measured part-load efficiency curves. In particular, the 152R100
  reference does not support the current 75 bar pressure cap.

For a first diagnostic, vary feed flow separately from shaft power. For
example, at 60 kW shaft power and an assumed 0.80 efficiency, the hydraulic
power balance gives a pump pressure rise of 57.6 bar at 30 m³/h, 31.7 bar at
54.5 m³/h, and 28.2 bar at the runner's nominal power-conversion flow of
61.2 m³/h. These are hypothetical pressure rises, not OEM operating points,
RO inlet pressures, or predictions of permeate production. A pump curve
cannot supply the membrane-channel pressure drop: the hydraulic system
curve and inlet/retentate pressures must be modeled or measured separately.
Do not use these references to revise the production WaterTAP assumptions,
assign zero-flow labels, or extend the candidate's validated range.

Guarded production dispatch
---------------------------

The coupled pump and fixed-valve candidate is installed as
``data/surrogates/ro_checked_700m2.json``. The runtime uses it only at
exactly 700 m² and 20--160 kW, inclusive. Other pump-on points still use
the unchanged ``ro_surrogate.json`` legacy RBF and are unvalidated. The
runtime logs the first fallback. Pressure and flow predictions may jump
at the dispatch boundaries because the two models do not agree there.

The simulation timeseries and SEA-Stack PTO diagnostics identify the source
in ``ro_surrogate_source``: ``watertap_coupled_700m2``,
``legacy_unvalidated``, or ``pump_off``. Totals that include fallback rows
are not fully validated. SEA-Stack pressure control searches the checked
branch when its pressure target is reachable there. Custom artifact
directories without the checked file continue using the flagged legacy
model. The validation and candidate-building scripts still compare against
the legacy RBF as a fixed baseline.

Validation below 108 kW
-----------------------

From the repository root, run ``python -m scripts.validate_ro_low_power``.
The sweep uses the original 700 m² WaterTAP 0D model with fixed design feed
and no bound relaxations. It checks 32 pump-on points from 20 to 107.99 kW,
plus a 108 kW anchor that is not included in the low-power metrics.
``results/ro_low_power_validation/comparison.csv`` reports the runtime
source, WaterTAP outcomes and errors. The companion ``summary.json`` records
coverage and the accuracy gate. A failed initialization, solve, or
residual check is unresolved, not evidence of zero production.

Seven points from 107.025 to 107.99 kW passed the numerical checks.
The legacy fallback missed the permeate-flow tolerance at all seven
(5.58 m³/h permeate MAE and 32.49 bar inlet-pressure MAE against
WaterTAP). The other 25 sampled points were unresolved. The lowest
converged point is not a physical startup threshold. Prior 1D solves
at 105 kW required relaxing the total pressure-drop bound and do not
count as validation for this sweep. These results predate the deployment
of the narrow extension described below.

Testing a narrow low-power extension
------------------------------------

Run ``python -m scripts.test_ro_low_power_extension`` from the repository
root. This offline check adds knots at 107.05, 107.50 and 107.80 kW at
700 m², using the original WaterTAP bounds. It reserves 21 separate
holdouts from 107.06 to 107.98 kW before solving. Training and holdout
solves start independently from a cold 108 kW anchor; the anchors must
match the deployed model and are not scored as holdouts.

The results directory ``results/ro_candidate_700m2_low_extension`` records
the split, solve statuses, and same-point candidate and legacy errors.
Passing the gate creates a separate offline artifact; the runtime does
not load it directly. The checked knots were subsequently promoted to the
production artifact. The test does not validate physical startup or any
lower power range.

Offline inlet-condition sweep
------------------------------

From the repository root, run::

    python -m scripts.sweep_ro_hydraulics

The 700 m² WaterTAP 0D reference is solved at every combination of four
feed mass flows (8.5, 12.75, 15.45, and 17 kg/s) and twelve absolute RO
inlet pressures (15--75 bar, including the 50.8235 bar reference at 108 kW).
Salinity, temperature, membrane settings, and original variable bounds
are unchanged. There is no pump model or power-to-pressure conversion in
the sweep; the 108 kW point is included only as a comparison anchor.

The CSV defaults to ``results/ro_hydraulic_sweep.csv``. It reports the
absolute retentate pressure before any downstream valve, calculated channel
pressure loss, and both water-equivalent and mixed-solution permeate flow.
Each row records the final initialization, solver and acceptance statuses.
Within each feed rate the sweep continues from the last accepted higher
pressure and retries a rejected continuation once with cold initialization;
both outcomes are recorded when a retry is needed. Rejected rows have blank
hydraulic outputs, not zero production. Accepted rows are checked numerical
solutions, not evidence that the SEA-Stack pump can reach those conditions.

Priority SEA-Stack power sensitivity
------------------------------------

Run ``python -m scripts.sweep_ro_hydraulics --priority-low-power`` for the
20--50 kW follow-up. The separate CSV, ``results/ro_priority_low_power_sweep.csv``,
covers five assumed feed rates from 4.25 to 17 kg/s at 14 power points,
with denser coverage at 32--50 kW and separate labels for 20 to below 32 kW.
It uses the same WaterTAP pressure prescription as the fixed-feed model
(0.80 efficiency, nominal volumetric flow obtained from 1000 kg/m³, 75 bar
cap). A 75 bar solve serves as a continuation anchor for each feed; it is
reported only if a requested power maps to it. Capped points are flagged.

Reduced-feed cases are sensitivity scenarios, not a pump curve or evidence
that SEA-Stack reaches those feed and pressure combinations. Failed solves
remain unresolved, not zero-production labels. This sweep does not change
the deployed surrogate.

Offline hydraulic-input surrogate
---------------------------------

Run ``python -m scripts.build_ro_hydraulic_surrogate``. At 700 m², the
prototype takes feed mass flow and absolute RO inlet pressure. It predicts
retentate pressure and both WaterTAP permeate-flow definitions. A rectangular
cell is retained only when all four corner solves and both reserved
interior holdouts pass. Each holdout must meet the flow tolerance for
both permeate definitions and the 2 bar retentate-pressure tolerance.
The evaluator rejects points outside retained cells rather than
extrapolating through unverified regions.

The ``results/ro_hydraulic_surrogate`` directory records the reserved
split, training and holdout status, errors, and offline artifact. The
holdout summary groups points by a nominal power proxy for prioritization
only. Actual power-only coverage still requires a pump, drive, and valve
model or independent hydraulic measurements. This artifact is not loaded by
the production runtime.

Replay one assumed pump and valve setup
--------------------------------------

Run ``python -m scripts.replay_ro_hydraulic_setup --run-dir`` followed by
the archived matched SEA-Stack run directory. The offline replay uses one
variable-speed positive-displacement pump and fixed retentate restriction
for both traces. It treats delivered RO power as shaft power, assumes
constant efficiency and flow proportional to speed, and sizes once at
the checked 160 kW point. The channel and valve use quadratic losses;
an assumed 28 bar effective osmotic threshold closes the simplified
membrane load. These are scenario assumptions, not a hardware selection.

The replay checks the resulting inlet conditions against the retained
hydraulic cells and separately checks the predicted retentate pressure
against the fixed valve (2 bar tolerance). ``results/ro_hydraulic_replay``
records each left-sample interval, predicted hydraulics, support status
and time/energy by power band. Unsupported pump-on rows are not
zero-production labels. The replay does not change either runtime.

Checking the assumed operating curve with WaterTAP
--------------------------------------------------

After the replay, run ``python -m scripts.validate_ro_hydraulic_curve``.
The script reads the saved pump and valve coefficients without refitting,
then solves 17 points from 20 to 50 kW plus the 160 kW anchor with the
original WaterTAP 0D bounds. Feed mass flow and absolute inlet pressure
are prescribed from the curve. The valve check uses WaterTAP's feed
and mixed-permeate volumes to compute the retentate flow, and compares
the resulting fixed-valve pressure with WaterTAP's outlet pressure
within 2 bar. A numerically accepted point can still fail this check.

``results/ro_hydraulic_curve_validation`` records the solver outcomes,
both permeate flow definitions, and the valve residual. Failed solves
remain unresolved, not zero-production labels. This is an offline
consistency check of an assumed setup, not field validation or deployment.

Full-range coupled offline candidate
------------------------------------

Run ``python -m scripts.build_ro_coupled_reference`` for the original-bound
reference. For the low-water-flux scenario and offline candidate, add
``--check-outlet-floor-sensitivity --run-dir`` followed by the matched
SEA-Stack run directory. Both modes use the same pump efficiency and size
the same restriction at 160 kW using the WaterTAP retentate volume.
The simplified replay curve supplies initial guesses only: WaterTAP
solves feed flow and RO inlet pressure jointly with shaft power, feed
salinity and the fixed retentate-valve equation.

The candidate requires complete training and a fresh midpoint holdout in
every interpolation interval. It checks both permeate definitions,
pressures, recovery and production classification, and checks shaft-power
and valve closure on the holdouts and both trace replays. Pump-off is
handled separately and there is no legacy fallback. The default results
directory is ``results/ro_coupled_reference``.

The offline full-range result lowers only the outlet water-flux floor
from 1e-4 to 5e-5 kg/m²/s. The separate
``--diagnostic-outlet-water-floor`` sweep checks sensitivity at 1e-9 kg/m²/s.
This does not change the transport equations or
relax salt flux, inlet water flux, or recovery. This is a model-based
scenario, not physical pump or product-quality validation. The original
bound results remain separate, and neither WaterTAP production nor the
SEA-Stack controls are changed by the builder. The promoted runtime uses
the same artifact coefficients and interpolation as this offline build.

Focused validation-logic tests:

.. code-block:: console

    python -m pytest tests/test_validate_ro_surrogate.py tests/test_build_ro_candidate.py -q

Site feed and product-quality screening
---------------------------------------

The following model-level screening imposes the specified inlet NaCl
concentration directly in g/L (equivalent to kg/m³), rather than treating
it as a mass fraction. It uses the previously sized pump and valve, fixed
membrane transport coefficients and an outlet water-flux floor of
5e-5 kg/m²/s:

.. code-block:: console

    python -m scripts.validate_site_ro_quality --setup results/ro_coupled_reference/sensitivity_summary.json --output results/ro_coupled_reference/site_quality_example.csv --salinity 25 35 41 --temperature 7 22 --power 20 24 28 32 40 48 56 64 72 80 88 96 104 112 120 128 136 144 152 160

Choose a new output path for each run. Each row records numerical and
hardware checks, modeled product NaCl, and whether an accepted point meets
400 mg/L. Rejected solves or hardware checks are not zero production or
proof of infeasibility. The results are sampled 0D model predictions, not
validated interpolation, field water-quality guarantees, or a calibrated
temperature response. The production surrogate is unchanged; the separate
SEA-Stack repository has an opt-in experimental controller for the restricted
candidate described below.

Restricted site-quality candidate
---------------------------------

Generate a training grid and independent holdouts using the same setup file
and distinct output paths:

.. code-block:: console

    python -m scripts.validate_site_ro_quality --setup results/ro_coupled_reference/sensitivity_summary.json --output results/ro_coupled_reference/site_training_new.csv --salinity 25 35 41 --temperature 7 22 --power 96 104 112 120 128
    python -m scripts.validate_site_ro_quality --setup results/ro_coupled_reference/sensitivity_summary.json --output results/ro_coupled_reference/site_holdouts_new.csv --salinity 27 33 36 39 --temperature 10 18 --power 98 110 118 126
    python -m scripts.build_site_ro_candidate --training results/ro_coupled_reference/site_training_new.csv --holdout results/ro_coupled_reference/site_holdouts_new.csv --output-dir results/site_quality_candidate_new

The builder rejects missing, failed, or invalid points and requires all 32
holdouts to pass its quality, flow, pressure and positive net-driving-pressure
checks. It writes comparisons and a summary; it writes ``candidate.json``
only if those checks pass. The separate SEA-Stack controller may reference
this file by absolute path; it does not replace the production model.
Passing sampled holdouts does not guarantee interpolation accuracy throughout
the continuous region or establish field water quality.
