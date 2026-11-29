# Mixer follow-up: design fixed before execution

This follow-up diagnoses the original campaign without changing its thresholds
or results. Primary questions: is alternating yaw limited by physical response
time, and does the sign fix preserve requested roll/pitch at the expense of yaw?

## Closed-loop experiment

Use the same SDK, pinned drone source, 300/900 Hz rates, noise distribution,
initial-condition distribution, 0.4 throttle, and six-second duration. Fix gain
and motor strength at 1.0. Use 32 fresh seed indices with master seed 20261129,
paired across both mixer variants and these five profiles:

1. Original alternating ±0.8 rad/s yaw with roll/pitch commands.
2. Same commands, but yaw amplitude ±0.2 rad/s.
3. Hold yaw +0.8 rad/s from 1 through 6 seconds, retaining original roll/pitch.
4. Original alternating yaw with zero roll/pitch commands.
5. Original roll/pitch commands with zero yaw command.

Total: 320 flights. Preserve the original 0.25 rad/s total RMS threshold; report
roll/pitch and yaw RMS separately, ground/tilt flags, yaw-headroom clipping, and
common roll/pitch/yaw allocation scaling. Score from 1 through 6 seconds before
ground crossing. Report selected-airborne results explicitly if necessary.
Also report yaw error in the last 0.25 seconds of each one-second command
segment, plus final-segment yaw error, to distinguish transients from settling.

Observe real SDK component states at every control tick using `jax.lax.scan`.
Validate observer final states against the original non-recording runner.
Save all per-flight metrics and seed-zero full-resolution traces for each
profile/variant, with plots. Representative seed zero is selected in advance.

## Mixer-only experiment

Run the actual source mixer in an Elodin world for identical inputs in both
variants: throttle 0.2, 0.4, 0.6; roll/pitch (0.2, 0.1), (-0.2, 0.1), (0, 0);
49 yaw inputs evenly spaced from -1.2 to 1.2. Total 882 mixer evaluations.
Undo the PWM thrust curve and project the four outputs onto the mixing matrix
to measure allocated roll, pitch, yaw, and collective in normalized units.
This is actuator allocation, not actual aerodynamic torque or flight tracking.

Compute headroom and allocation scale from the pinned algorithm for diagnosis,
but verify those calculations against actual SDK PWM outputs in every sampled
mixer evaluation and flight tick. Do not substitute the diagnostic equations
for the source mixer in simulation.

## Interpretation

Estimate the model's optimistic steady-state yaw acceleration bound from its
actual PWM bounds, RPM curve, torque fit, yaw factors, and inertia. Compare
the minimum time to reverse 1.6 rad/s with the one-second command dwell. The
bound ignores motor lag and competing control demands; it is not a hardware
specification. Equal roll/pitch inertias remove the yaw gyroscopic cross term
for this configuration.

Compare paired changes descriptively. Thirty-two seed indices are independent
within a profile; profiles reuse seeds and are correlated. Do not claim a
universal win, significance across profiles, or physical-robot performance.
