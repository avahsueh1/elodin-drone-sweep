# Revised yaw-tuning objective: fixed design

Committed before applying the new selector or running new evaluation seeds,
November 29, 2026. This follows the negative held-out result of the first PID
search. The objective is intentionally informed by that finding, but the next
evaluation set is independent and will not be used to revise the selection.

Reuse the existing 10,560 training flights in `results/yaw-tuning/training.csv`
(four seed indices, 55 candidates per strength, six maneuvers, both mixers).
Do not use the previous held-out rows to rank candidates. Retain the candidate
grid, source physics/controller implementation, and one gain selection per
motor strength shared across both mixers. Strengths: 0.8, 1.0, 1.2, 1.6x.

For each strength, minimize the equally weighted mean over training trials:

`J = mean(yaw_RMS / amplitude) + 0.5 * mean(max(0, 1-response)^2)`
`    + 2 * failure_fraction + 4 * newly_failed_fraction`

Here response is mean(actual yaw rate * target yaw rate) divided by mean(target
yaw rate squared). Newly failed means that exact paired baseline trial passed
but the candidate fails. Response=0 is nonresponse, response=1 is perfect
tracking in this diagnostic; RMS still penalizes oscillations/overshoot. This
is not a direct phase measurement.

Hard eligibility constraints, evaluated on training only:

- No newly failed paired trial, ground crossing, or increased tilt failure count.
- For every amplitude/dwell/mixer group, mean roll/pitch RMS <=102% of baseline.
- Mean response in each group >= baseline minus 0.01.
- Mean final-quarter yaw RMS in each group <=105% of baseline.

Failure penalties are recorded even for rejected candidates; newly-failed
penalty is zero for eligible candidates because the hard rule also protects
individual previously passing training trials. Baseline stays in the search
and must be eligible. Ties use the existing candidate order. Publish every
score component and rejection reason. Do not expand or alter the candidate
grid after inspecting the new test set.

Freeze the selection before generating 64 fresh paired seed indices with
master seed 20261203. Evaluate original gains, the previous objective's frozen
gains, and the revised objective's gains, with both mixers on all six original
rapid-reversal profiles. New flights: 4 strengths x 3 strategies x 64 seeds x
6 profiles x 2 mixers = 9,216. Training data are reused, not rerun.

Everything else remains fixed: 18-second flights, active seconds 1-17,
amplitudes 0.2/0.4/0.8 rad/s, dwell 1/2 s, nominal roll/pitch gains, throttle
0.4, and 300/900 Hz control/physics. Failure criteria remain 0.25 rad/s full
rate RMS after the first second, ground crossing, or tilt above 75 degrees.

Report paired changes vs original gains, direct mixer comparisons at identical
gains, per-profile yaw/RP/tail errors, response, and failures. A training guard
is not a guarantee on new seeds. These are finite-grid simulation results,
not an optimal controller, hardware gain recommendation, or significance claim.
