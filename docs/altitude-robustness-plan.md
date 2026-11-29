# Disturbed-start and sensor-noise evaluation: fixed design

Freeze all altitude/yaw gains, limits, reference timing, and acceptance from the
altitude-hold milestone. No tuning after this study. Nominal motor strength only.
Test +/-90-degree turn and return with both mixers, paired initial conditions
and noise seeds. Motors begin stopped. Flight duration 29.74 seconds.

Four conditions: nominal/no-noise (one deterministic control per sign/mixer),
nominal/noisy, disturbed/no-noise, disturbed/noisy (32 seeds each). Total 388
flights and 194 old/fixed pairs. Master seed 20261205. Reuse the same 32 seed
indices across disturbed/noisy conditions and both signs, not independent draws
for every flight. Do not count the deterministic baseline as 32 observations.

Disturbed starts: independent roll/pitch N(0,3 degrees), clipped +/-8 degrees;
yaw initially zero. Body rates N(0,0.1 rad/s), clipped +/-0.3. World linear
velocities N(0,0.15 m/s), clipped +/-0.4. Height uniform [9.9,10.1] m. These are
bounded disturbances chosen before results, not operational reliability claims.

Noise-on uses existing seeded gyro white noise, bias drift and filtering plus
height white noise sigma 0.03 m and vertical-speed white noise sigma 0.05 m/s
at 300 Hz. Per-flight fixed sensor bias has sigma 0.02 m / 0.03 m/s. Height and
velocity use separate deterministic random streams from the gyro. Noise-off
uses true measurements. Attitude feedback and tilt compensation still use true
orientation: this is not an estimator evaluation, and there is no position hold.

Keep every flight and original acceptance: height 9.5–10.5 m including startup,
final-second height error <=0.10 m and |vz|<=0.10 m/s; both yaw destinations
within 5 degrees and |yaw rate|<=0.05 rad/s throughout their final hold second;
peak tilt<=15 degrees, peak |yaw rate|<=0.8 rad/s, no ground/nonfinite states.
Lower height/tilt envelope is sampled at physics substeps, maximum height and
final windows at control ticks. Nonfinite states invalidate the run. Ground
crossings count as failures and no post-ground tracking success is reported.

Save inputs and hashes, all per-flight metrics and paired differences. Retain
seed-zero full traces and the lowest-minimum-height trace in each sign/mixer/
condition cell (the latter is explicitly selected after the run for diagnosis).
Audit retained traces independently; assert pairing/counts/flags for all rows.
Use descriptive results, not significance claims from correlated pooled flights.
