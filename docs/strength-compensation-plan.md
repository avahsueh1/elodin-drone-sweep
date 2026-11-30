# Frozen strength-compensation evaluation

Use a vertical impulse observer to estimate effective thrust strength without
reading the true trial multiplier. Integrate nominal modeled lift from measured
rotor RPM and true attitude with a trapezoidal rule at 300 Hz. Every 75 ticks,
divide measured vertical-velocity change plus gravitational impulse by modeled
lift impulse. Skip insufficient excitation (<25% of gravitational impulse),
clamp candidates to [0.6,1.4], and blend with the previous estimate at weight 0.5.
Start the estimate at 1 in every flight, including hover starts. Fixed velocity
bias cancels within a window. Drag is not explicitly modeled by the observer;
RPM bias may be absorbed as effective strength. No claim of identifying motor
hardware parameters in the presence of biased measurements.

Use estimated strength in the force-to-RPM conversion and startup compensation.
Retain startup gain 4, fade by one second, yaw lead 1.2 s, all altitude/rate gains,
integral and acceleration limits, 9.37-second legs and five-second holds.
Baseline is the previous nominal-model controller. No truth-based strength
calibration or retuning by cell. True attitude remains supplied to both.

Development: master seed 20261209, 8 indices, both controllers, strengths
0.8/1/1.2, exact/moderate/stress RPM feedback, both starts, signs and mixers:
1,152 executions. Settings are fixed by this design; no parameter search.
Before evaluation, require fewer failures with adaptation and no newly failed
matched development flight, across all three strengths. If this gate fails,
do not run evaluation; diagnose using development only.

Evaluation: master seed 20261210, 64 unseen indices, same factorial design:
9,216 flights. All gyro/altitude/RPM noise and start distributions match the
previous RPM campaign. Same full-flight 9.5-10.5 m band, final-second height
error <=0.1 m and vertical speed <=0.1 m/s, yaw/tilt/rate/ground thresholds.
No adjustment after evaluation begins. Report failures and paired regressions.
These executions share seed indices and are not independent samples.

Retain scores at full resolution. For evaluation, retain the lowest-height case
per controller/strength/noise/start/sign/mixer at 30 Hz plus final sample, labeled
as a post-run diagnostic. Adaptive traces add five columns: estimated strength,
window impulse, sample count, reference measured velocity, previous nominal
vertical thrust acceleration. Validate provenance, seed separation, paired
inputs, estimator bounds and retained trajectories. Existing experiments retain
their original controller by default.
