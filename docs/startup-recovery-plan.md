# Startup descent braking: development and fresh evaluation

Use corrected torque physics and the existing adaptive strength estimator.
Add temporary acceleration gain on measured downward speed only: gains
0 (baseline), 2, 4 or 8 /s, full effect through 1 second, fade to zero at
1.5 seconds. Preserve the existing +/-4 m/s^2 acceleration cap, all other gains,
RPM compensation, observer, maneuver timing and pass/fail requirements.
The entire startup interval remains scored; no true motor strength is supplied.

Development master 20261212, 12 seed indices, three strengths 0.8/1/1.2,
moderate/stress RPM, stopped/hover starts, both signs and both mixers: 2,304
flights across four candidates. A global candidate is eligible only if it
introduces no failed matched development case. Rank by failures, worst height
error, then smaller gain. Require fewer failures than baseline before evaluation.

Freeze selection in a hashed file before evaluating master 20261213, 64 unseen
indices and the same conditions, baseline versus selected gain: 6,144 flights.
No tuning on evaluation results. Shared seed indices mean executions are paired,
not independent samples. Keep full-rate scores and lowest/highest trajectories
per cell at 30 Hz plus extrema/final samples. Preserve all failures.
