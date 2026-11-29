# Yaw amplitude, dwell time, and motor strength: fixed design

Design committed before execution, November 29, 2026.

- Amplitudes: 0.1, 0.2, 0.4, 0.8 rad/s.
- Dwell between yaw reversals: 1, 2, 4, 8 seconds.
- Motor thrust and reaction-torque multipliers: 0.65, 0.8, 1.0, 1.2, 1.6.
- Both source mixer variants; nominal PID gains, throttle 0.4.
- 16 fresh seed indices, master seed 20261130, paired across all cells.
- 2,560 flights: 4 x 4 x 5 x 16 x 2. Each flight lasts 18 seconds:
  one second neutral, 16 seconds alternating yaw, one second neutral.
  Fixed duration prevents longer dwell from automatically meaning longer exposure.
- Roll/pitch commands repeat the original four-second sequence during the
  active window: (0.2,0.1), (-0.2,0.1), (0.2,-0.1), (-0.2,-0.1) rad/s.
  Their timing stays fixed when yaw dwell changes.
- Same actual SDK, 300/900 Hz rates, mass/inertia, initial conditions, and
  gyro-noise distribution as the preceding experiment. Original files/results
  remain unchanged.

Preserve the original failure criterion: total rate RMS >0.25 rad/s after
the first second, ground crossing, or tilt >75 degrees. Tracking excludes
post-ground data. Nonfinite states invalidate the campaign.

Separately measure active-window yaw RMS, roll/pitch RMS, yaw RMS divided by
command amplitude, and yaw RMS in the final quarter of each constant-command
segment. The absolute threshold is easier to satisfy at small amplitudes;
normalized error and segment-tail error help reveal lag hidden by a pass.
Record common RPY allocation scaling, per-trial flags, and scoring duration.

Compare before/after tracking only on pairs that stay above ground throughout
both flights, and label that selected subgroup. Failure counts still include
all trials. If no pair remains airborne, do not invent a tracking mean.
Separate ground failures from tracking/tilt to expose the fixed-throttle lift
confound when motor strength is reduced. This is not a torque-only experiment:
strength scales both lift and reaction torque.

Compare each command reversal with the optimistic model bound
2 * amplitude / (0.4133214173 * strength) seconds. Dwell shorter than that
bound cannot complete a full reversal at the model's maximum steady torque;
longer dwell is only a necessary capacity check, not a guarantee of tracking.
Motor lag and competing roll/pitch demands remain in the simulation.

Save raw trial metrics, paired grid summaries, input hashes, source hashes,
dependency versions, and plots. Report descriptive results with 16 seeds per
cell; shared seeds correlate cells. No hardware or statistical-significance
claim, and no alteration of the design to improve results after inspection.
