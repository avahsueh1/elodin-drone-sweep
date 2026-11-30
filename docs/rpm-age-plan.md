# Age-aware RPM compensation: development and held-out evaluation

Keep all altitude/yaw/startup gains, observer gains, maneuver timing, physics,
noise and six transport profiles unchanged from the RPM transport campaign.
Use 0.8/1/1.2 motor strengths, both mixers, stopped/hover starts and +/-90 turns.

The new estimator propagates commanded PWM through the nominal first-order
motor model, keeps predicted RPM history, and transports the residual between
an old noisy RPM reading and its same-time prediction forward to the present.
The measurement weight transitions from raw to projected RPM as age increases.
Both startup compensation and the strength observer consume this current-time
estimate. No true RPM, true strength, future command or undispatched sample is
available to the compensation function. Initial prediction uses the delivered
initial sample. The motor curve/time constant match the simulation's nominal
configuration; this study does not establish robustness to model mismatch.

Candidates: baseline (no correction), full projection reached at 10, 30 or
100 ms of reading age. Fresh zero-age readings are unchanged. Samples older
than the 300 ms retained history use the model alone. Initial missing feedback
uses the transport's zero initial hold; the policy does not infer true hover RPM.

Development: master seed 20261215, 12 indices, 4 candidates, 6 profiles,
3 strengths, 2 starts, 2 signs, 2 mixers = 6,912 executions.
Rank by (failed flights + 2 * newly failed matched flights, worst height
deviation, declared candidate order). This penalizes new failures but does not
promise none. Require fewer total failures than baseline before evaluation.
Select one global horizon, save/hash selection before any evaluation starts.

Evaluation: master 20261216, 64 new indices, baseline versus frozen selection,
same conditions = 18,432 executions. No retuning after seeing evaluation.
Check seed streams against every prior saved input. Flights sharing indices
are paired, not independent statistical samples.

Keep full-flight 9.5-10.5 m, final-second height error <=0.1 m and speed <=0.1 m/s,
and existing yaw/tilt acceptance. Report saved and newly failed baseline cases,
height-band passes separately from settling/full passes, and per-strength/mixer
results. Save full-rate scores and representative lowest/highest traces.
Require native SDK tests before workers, and an independent hash/coverage/
selection/seed/acceptance audit after download. All evidence is simulation only.
