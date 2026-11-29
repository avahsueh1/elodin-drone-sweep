# First maneuver-planner milestone: 90-degree turn and return

Completed November 29, 2026. The new planner generates a smooth, rest-to-rest
heading trajectory, chooses a duration from motor-model limits, and executes it
through heading feedback plus yaw-rate feedforward in the actual Elodin SDK.
**All four planned flights passed the predeclared yaw acceptance criteria:**
positive and negative 90-degree turns, each with the old and corrected mixer.
All four matched-schedule abrupt-command baselines also passed.

This is a yaw-control milestone, not a practical hovering maneuver: fixed
throttle made the planned flights climb from 10 m to **178.87 m**. Altitude and
position control are not implemented. The large climb is explicitly retained
in the plot and results, and must be addressed before claiming a usable flight
maneuver.

## What was built

- `native/maneuver_plan.py`: SDK-independent quintic heading planner, input
  validation, exact duration bounds, and per-destination acceptance scoring.
- `native/maneuver.py`: Elodin adapter with true-heading feedback, planned
  yaw-rate feedforward, roll/pitch leveling, and the existing rate PID/motors.
- `native/maneuver_report.py` and `native/audit_maneuver.py`: saved-trace plotting
  and an independent acceptance/provenance audit.
- `native/tests/test_maneuver_plan.py`: checks both signs, endpoints, derivatives,
  integrated turn angle, limits, invalid inputs, and missed-destination rejection.
- `.github/workflows/maneuver.yml`: reproducible Linux run and artifact export.

The [fixed test design](maneuver-milestone-plan.md) was committed before execution.
No gains, timing rules, thresholds, or initial conditions were retuned after
viewing these results. Both signs start level, at heading zero and height 10 m,
with zero velocity/rates, nominal motor strength, and sensor noise disabled.

## Planned timing

For normalized time s, heading follows q(s)=10s³−15s⁴+6s⁵. Exact extrema of
its derivatives set the required duration: maximum normalized rate 15/8 and
maximum normalized acceleration 10/sqrt(3). The duration is rounded upward to
a 300 Hz control tick.

The caller requests 2 seconds per leg. With a 0.4 rad/s rate limit and acceleration
limit 0.1033304 rad/s² (25% of the nominal optimistic torque/inertia bound), the
planner explicitly extends each leg to **9.37 seconds**. It does not claim to
satisfy the original two-second deadline. The total schedule is 29.74 seconds:
1 second initial neutral, 9.37 turn, 5 hold, 9.37 return, 5 final hold.

The acceleration bound describes the reference, not a guarantee about actual
motion under motor lag or shared allocation. The heading gain is 0.6/s; roll/pitch
leveling gain is 2/s. The yaw-rate command is capped at 0.6 rad/s. Original rate
PID gains and fixed throttle 0.4 are unchanged. This is our own outer control loop,
not upstream `attitude_control`, and does not validate PR #1017.

## Measured results

Values below are for the positive turn with the corrected mixer. The negative
planned turn is symmetric; old/fixed planned traces are identical here. This
level, noise-free maneuver does not demonstrate a mixer-fix benefit.

| Measure | Planned trajectory | Abrupt heading baseline |
|---|---:|---:|
| Both destinations passed | Yes | Yes |
| Final outbound heading error | 0.643° | 0.263° |
| Final return heading error | 0.635° | 0.330° |
| Final return absolute yaw rate | 0.00300 rad/s | 0.0000601 rad/s |
| Peak absolute yaw rate | 0.3751 rad/s | 0.5445 rad/s |
| Outbound overshoot | 9.58° | 5.31° |
| Return overshoot beyond zero | 9.59° | 5.23° |
| Final height | 178.87 m | 182.52 m |

Success requires error <=5° and absolute yaw rate <=0.05 rad/s for every tick
in the final second of **both** five-second holds, plus no ground crossing or
nonfinite state, peak tilt <=15°, and peak yaw rate <=0.8 rad/s. All eight flights
met those specific criteria. Planned-flight minimum height was 9.659 m; tilt
remained effectively zero. Motor PWM stayed inside the modeled bounds.

The planned flight enters and remains within both settling tolerances about
2.12 seconds into each hold. `settling_seconds` in the saved summary measures
from the scheduled trajectory-end/hold-start, not from the maneuver command.
The abrupt baseline had already settled by that boundary, so its value is one
sample (0.00333 seconds); this does not mean it performed a turn in one sample.

The planner lowers peak yaw rate, but it has **more overshoot and larger final
errors** than the abrupt baseline in this first configuration. Its 5.36° RMS
error relative to the smooth heading reference is not a fair general-purpose
performance ranking against the abrupt command, which asks for a different
transient. Neither this result nor the reference limits establish optimality,
robustness, or hardware performance.

![Turn, return, rates, and height](../results/maneuver-milestone/turn_and_return.png)

## Validation and reproduction

[Linux validation run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46312890552):
**27 tests passed**, all eight flights completed, all four planned flights passed
acceptance, and the independent saved-output audit passed. Measurements were
produced at commit `3458eba` using Elodin 0.21.0/JAX CPU (`World.to_jax`), 300 Hz
control, and 900 Hz physics. The downloaded artifact passed the same audit locally.
The audit checks source/trace hashes, timing, finite outputs, each destination's
last-second acceptance using integer sample windows, reference limits, and PWM.

Run from the repository root on supported Linux with `native/requirements-lock.txt`:

```sh
python native/maneuver.py --angle-deg 90 --requested-duration 2 --out results/maneuver-milestone
python native/audit_maneuver.py results/maneuver-milestone
```

The default command includes both signs, both mixers, and the abrupt baseline.
Run `python native/maneuver_report.py results/maneuver-milestone` to regenerate
the figure without the SDK. Raw traces, metadata, scores and the plot are under
[`results/maneuver-milestone`](../results/maneuver-milestone).

Next development priorities are altitude hold, then reduction of heading
overshoot/lag, followed by a frozen-design evaluation with disturbed initial
conditions, noise and different motor strengths. Those are not yet validated.
The earlier nominal timestep check does not establish convergence for this new
mission, and these deterministic cases are not a statistical reliability study.
