# Altitude hold: 90-degree turn and return at 10 m

Completed November 29, 2026. **All four deterministic flights passed both the
unchanged yaw criteria and the new altitude criteria:** +/-90-degree turns and
returns, each with the old and corrected mixers. The old and fixed mixer traces
are identical for each turn direction in this level, noise-free case.

| Measurement | Old mixer | Corrected mixer |
|---|---:|---:|
| Yaw + altitude passes | 2 / 2 | 2 / 2 |
| Minimum height, including motor startup | 9.55354 m | 9.55354 m |
| Maximum sampled height | 10.09600 m | 10.09600 m |
| Final height | 10.00110 m | 10.00110 m |
| Whole-flight height RMS error | 0.09174 m | 0.09174 m |
| Final-second maximum height error | 0.00110 m | 0.00110 m |
| Final-second maximum absolute vertical speed | 0.00585 m/s | 0.00585 m/s |
| Outbound final heading error | 0.85334° | 0.85334° |
| Return final heading error | 0.85774° | 0.85774° |

Both signs agree to the shown precision. In the previous fixed-throttle planned
flights, final height was 178.87 m. Those historical traces are preserved under
`results/maneuver-milestone`; this new run uses the same initial conditions,
trajectory, heading gains, rate PID, and nominal motor strength, with collective
throttle now supplied by the altitude controller.

The startup dip is real: motors start stopped, and the lowest sampled height is
at about 0.743 seconds. There is no hidden spin-up period or discarded initial
window. Peak height error is 0.44646 m, only about 5.4 cm inside the prescribed
0.5 m limit. This is a successful nominal demonstration, not evidence of a large
robustness margin. It stays near 10 m, not exactly at 10 m at every instant.

![Heading, altitude and vertical speed](../results/altitude-hold/altitude_turn_and_return.png)

## Controller and implementation

`native/altitude_control.py` implements height/vertical-speed feedback and the
motor inverse. The requested vertical acceleration is
`2*(10-z) - 2.8*vz + 0.4*integral(10-z)`, clipped to +/-4 m/s². The integral is
bounded to +/-2 m s and stops accumulating when acceleration saturation would
be driven further in the same direction. Gravity compensation and a bounded
body-thrust vertical-projection correction convert acceleration to total thrust.

The controller uses the same RPM-squared thrust fit as the simulator. It finds
the first piecewise-linear crossing of the measured RPM/PWM curve, then applies
the mixer's thrust-curve transformation to obtain collective input. Measured
RPM is not strictly monotonic, so using RPM as the sorted argument to a simple
inverse interpolation would be invalid. Two hundred in-range thrust values are
checked by reconstructing thrust through the forward model, including the small
reversals in the data. Below/above the endpoint range, the command saturates at
the motor PWM bounds. This equal-motor inverse is feedforward; feedback corrects
errors caused by dynamics and mixed yaw demand.

`native/altitude.py` connects this controller to the existing maneuver planner
and records vertical speed, collective input, requested thrust and integral
state in addition to the original flight trace. `native/maneuver.py` gains
optional controller/component hooks; its default fixed-throttle path is retained.
`native/altitude_report.py` audits saved outputs and regenerates the plot.

The commanded collective ranges from about 0.2774 to 0.3908. No motor warm-up,
new heading gains, or changed yaw timing was introduced. Each leg is still
9.37 seconds, with five-second settling holds, for a 29.74-second mission.
Heading overshoot remains about 9.64° on the outbound leg; this change addresses
height, not the outstanding yaw transient-control problem.

## Fixed acceptance and validation

The [test design](altitude-hold-plan.md) was committed before execution. Altitude
acceptance requires remaining within 9.5–10.5 m including startup, plus height
error <=0.10 m and absolute vertical speed <=0.10 m/s on every final-second
sample. Overall acceptance also requires the earlier heading/rate conditions at
both destinations, tilt/rate limits, and no ground crossing or nonfinite state.
The minimum height is latched at 900 Hz physics substeps; the maximum and final
windows use 300 Hz control samples. The upper-height bound is therefore sampled,
not a continuous-time guarantee.

[Successful Linux run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46313985229):
**29 tests passed**, all four flights passed, and the saved-data audit passed.
The downloaded results passed that audit locally as well. It verifies source
and trace hashes, finite values, timing, PWM bounds, integral bounds, and both
altitude and yaw acceptance from the recorded traces. Source commit: `0987e38`.
Execution used the actual Elodin 0.21.0 SDK with JAX CPU, 300 Hz control and
900 Hz physics. No gains or acceptance thresholds were changed after the run.

Reproduce from the repository root using the locked Linux SDK environment:

```sh
python native/altitude.py --out results/altitude-hold
```

Or dispatch `.github/workflows/altitude-hold.yml`. To audit and regenerate the
plot without the SDK, run:

```sh
python native/altitude_report.py results/altitude-hold
```

## Limits and next work

This uses true simulated height, attitude and velocity, nominal motor strength,
zero initial disturbances and no sensor noise. It adds altitude hold, not
horizontal position hold or an estimator. Identical mixer outcomes here do not
contradict the allocation differences seen in earlier stressed cases. The next
useful tests are disturbed starts, sensor noise, motor-strength changes and
mission-specific timestep convergence, with the design frozen before evaluation.
The motor inverse currently assumes nominal strength; a strength-variation test
must explicitly distinguish model knowledge from unmodeled strength error.
No hardware, wind robustness, or statistical reliability claim is made.
