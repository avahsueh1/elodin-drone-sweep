# Native SDK experiment

The [revised objective study](../docs/yaw-objective-v2.md) reuses prior training
data, adds response/failure penalties and eligibility guards, and evaluates
64 fresh seeds per case. Run `python native/yaw_tuning_v2.py` on Linux.

The [yaw PID tuning study](../docs/yaw-tuning.md) searches gains on training
seeds and freezes one setting per strength before held-out evaluation. Run
`python native/yaw_tuning.py` on Linux. Original gains remain the default.

The [yaw amplitude/dwell/motor-strength campaign](../docs/yaw-envelope.md)
adds a fixed-duration, 2,560-flight grid. Run `python native/yaw_envelope.py`
on supported Linux; its report can be regenerated without the SDK using
`python native/yaw_envelope_report.py results/yaw-envelope`.

The [mixer diagnostic follow-up](../docs/mixer-followup.md) adds axis-specific
histories, headroom measurements, five controlled flight profiles, and an
identical-input mixer comparison. Run `python native/followup.py` on Linux.

This directory executes the actual Elodin Python SDK (`elodin==0.21.0`) with
`World.to_jax`, JAX CPU compilation, and Elodin's `six_dof` integrator. It does
not call the native `elodin monte-carlo` CLI or the Cranelift backend.

The drone source snapshot in `vendor/drone` is from upstream commit
`7776840bfb930104bbc4139759ef13c2d985e718`. The before variant is unchanged;
the after variant applies exactly the one-line sign fix in PR #1014 in memory.
The loader refuses to patch if the expected expression does not occur once.

On a supported Linux host (validated on Ubuntu 24.04 x86-64, Python 3.13.9):

```sh
python -m pip install -r native/requirements-lock.txt
python -m pytest native/tests native/vendor/drone/test_util.py -q
python native/run.py --quick
python native/run.py
```

Full design: 7 PID multipliers x 7 motor-strength multipliers x 16 seeds x
2 maneuvers x 2 mixer versions = 3,136 six-second flights. Quick mode runs 144.
Parameters, seeds, input hashes, source hashes, dependency versions, raw rows,
paired comparisons, and plots are saved under `results/native` for a full run.

The six-second pitch maneuver matches the original study. A separately specified
yaw-stress maneuver adds alternating ±0.8 rad/s yaw commands with small roll
and pitch commands. Both designs are fixed before inspecting the results.
The objective is to measure outcomes, not to assume the fix improves every flight.

The example's EDU-450 dynamics, rate PID, mixer, RPM response, thrust curve,
gyro-noise covariance/bias drift and gyro filter are retained. Experiment code
adds per-trial gain/thrust multipliers and seed inputs. The throttle is 0.4,
initial height is N(10, 0.2²) m, initial Euler components are N(0, (3°)²),
body rates N(0, 0.15²) rad/s and world linear velocities N(0, 0.1²) m/s.
The same trial index reuses initial conditions and gyro noise across parameter
cells, profiles, and mixer variants. Trials within each cell have distinct seeds.
There is no outer attitude controller, altitude hold, MEKF update, or contact model.

Failure is latched ground crossing (z <= 0), tilt >75°, or rate-vector RMS
tracking error >0.25 rad/s after the first second. Envelope checks run at every
900 Hz physics substep. Tracking and motor-bound saturation metrics exclude
post-ground-crossing data; a trial with ground crossing already counts as failed.
The integrator continues after crossing, but post-impact states are not physical.
Any nonfinite state invalidates the campaign rather than being silently dropped.
Before/after continuous tracking comparisons use only pairs without ground
crossing in either variant; this is a selected subgroup, not all-flight performance.

The full 3,136-flight campaign and all 10 native/source utility checks passed on Linux:
[validation run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46221785175).
Failure counts were unchanged: pitch 265/784 and yaw stress 784/784 per variant.
See the [results and limitations](../docs/native-validation.md).
Checks cover seed-zero agreement with the upstream gyro, deterministic replay,
distinct-noise seeds, near-freefall at zero motor strength, and nominal
900/1800 Hz physics timestep convergence with sensor noise disabled. They do
not establish timestep convergence across the entire failure boundary.

The broad original NumPy fallback results remain in `results/full` and are not
overwritten or relabeled as native results. Different gyro filtering/noise and
integration make this a new experiment, not a claim of numerical parity.

## Torque-limited command shaping

Run `python native/yaw_shaping.py --out results/yaw-shaping` on Linux with the
locked dependencies, then `python native/yaw_shaping_report.py results/yaw-shaping`
and `python native/audit_yaw_shaping.py results/yaw-shaping` from the repository
root. The latter two commands need NumPy/matplotlib and Git, not Elodin.

This fixes original yaw gains and compares raw commands with 100% and 50%
steady-state torque-capacity slew limits. All main failures and yaw tracking
metrics use the original request; shaped-reference failures are a separate,
easier task. Design and caveats: [predeclared plan](../docs/yaw-shaping-plan.md).

## Drone maneuver planner

The first application milestone is a deterministic yaw turn-and-return demo:

```sh
python native/maneuver.py --angle-deg 90 --requested-duration 2 --out results/maneuver-milestone
python native/audit_maneuver.py results/maneuver-milestone
```

Run with the locked Linux SDK environment above, or dispatch `maneuver.yml`.
The demo tests both signs and mixers, plus a matched-schedule abrupt-heading
baseline. It writes planned timing, actual flight traces, an acceptance summary,
and a plot. It exits unsuccessfully if any planned maneuver misses the fixed
acceptance criteria, while retaining results for diagnosis.

`maneuver_plan.py` contains the SDK-independent trajectory generator and scoring;
`maneuver.py` connects heading feedback and rate feedforward to the actual SDK;
`maneuver_report.py` regenerates plots from saved data. The planner extends a
requested duration when necessary and exposes the extension. It supports turns
smaller than 180 degrees from a zero heading in this initial demo. This uses true
simulated attitude and fixed throttle, not an estimator or altitude/position hold.


## Altitude hold

Run `python native/altitude.py --out results/altitude-hold` in the locked Linux
SDK environment, or dispatch `altitude-hold.yml`. This repeats both signed
planned turns and both mixers with true-height/vertical-speed feedback targeting
10 m. `python native/altitude_report.py results/altitude-hold` audits source/trace
hashes and acceptance and regenerates the plot without needing the SDK.
See [results and scope](../docs/altitude-hold.md). The earlier fixed-throttle
maneuver remains reproducible through its original command and saved results.

## Disturbed starts and sensor noise

Run `python native/altitude_robustness.py --out results/altitude-robustness` on
Linux with the locked SDK environment, or dispatch `altitude-robustness.yml`.
The frozen controller is evaluated in four start/noise conditions, both turn
signs, and both mixers. A valid run retains failed missions; only invalid data
or audit failures fail execution. Unlike the nominal demonstration, this run
must not assert that every disturbed flight succeeds.

`python native/altitude_robustness_report.py results/altitude-robustness` audits
and regenerates the summary without the SDK. `flights.csv` includes every trial;
`paired.csv` compares matching mixer inputs. Full traces are retained for seed
zero and each cell's lowest-height flight, explicitly labeled in metadata.
Noise affects the gyro and altitude measurements; orientation remains true
simulated attitude. See the [predeclared design](../docs/altitude-robustness-plan.md).

## Startup recovery and yaw lead

Run `python native/recovery.py --out results/recovery` in the locked Linux SDK
environment, or dispatch `recovery.yml`. This develops startup compensation and
yaw lead on eight development seeds, freezes the selection, and evaluates the
baseline/recovery/combined strategies on 64 unseen seeds. Motor initialization
is an explicit `stopped` versus `hover` condition; scores retain the full startup
window. `python native/recovery_report.py results/recovery` independently replays
the selection from saved development scores, audits provenance/pairs, and plots
the evaluation without the SDK. See the [fixed design](../docs/recovery-plan.md).

The new control options default to zero in the existing maneuver and altitude
APIs, preserving earlier experiments. `altitude.controller(startup_gain=...)`
and `maneuver.build(yaw_lead=...)` expose the improvements for reuse; selected
values are stored in `results/recovery/selected.json` after a successful run.

The checked-in campaign selected `startup_gain=4.0` and `yaw_lead=1.2` seconds.
All 512 combined evaluation flights pass; both settings were chosen before
the evaluation. See the [results and assumptions](../docs/recovery.md).

## Noisy RPM and motor strength

The `rpm-strength.yml` workflow runs `rpm_strength.py` for strengths 0.8, 1,
and 1.2. It freezes the selected recovery settings and compares exact,
moderate, and stress RPM observations on 64 fresh paired seeds. The controller
retains its nominal motor model; only physical hover initialization knows the
actual strength. Noise levels are synthetic, and RPM is used only during startup.

Run `python native/rpm_strength_report.py results/rpm-strength` to audit the
three saved strength folders and regenerate paired comparisons and the plot.
See [the design](../docs/rpm-strength-plan.md) and [results](../docs/rpm-strength.md).
Nominal-strength cases all pass, but neither 0.8x nor 1.2x meets altitude
acceptance with this frozen controller. No evaluation-driven retuning is included.

## Adaptive motor-strength compensation

Dispatch `strength-compensation.yml` to run the development gate before the
fresh-seed evaluation. The controller estimates effective thrust strength from
windowed vertical impulse and measured RPM; it never reads the trial multiplier.
The existing gains and limits remain fixed. `recovery.runner(..., adaptive=True)`
enables it; the default preserves the earlier nominal-model controller.

Each stage runs strengths 0.8, 1, and 1.2, both controllers, both mixers,
both starts and turn directions, and three RPM-noise levels. Download the six
artifacts under `results/strength-compensation/{development,evaluation}/strength-N`.
Then run `python native/strength_compensation_report.py results/strength-compensation`
to audit provenance, paired inputs, acceptance and saved traces, and regenerate
the summary and plot without the SDK. See the
[predeclared design](../docs/strength-compensation-plan.md).

## Weak-motor startup descent recovery

`startup-recovery.yml` evaluates bounded early descent braking on development
seed 20261212, selects a single gain across all tested strengths/noise/starts,
and only then evaluates baseline versus that gain on seed 20261213.
The controller uses corrected torque physics, noisy RPM and adaptive strength.
No matched development failure may be introduced by an eligible candidate.

The correction adds `gain * max(-measured_vertical_speed, 0)` to the existing
acceleration demand, preserving its +/-4 cap. It fades between 1 and 1.5 seconds.
Enable with `recovery.runner(..., adaptive=True, corrected_torque=True,
startup_braking=gain)`; the default gain remains zero for historical replay.
The chosen value is stored in `results/startup-recovery/selected.json`.

Download development and evaluation artifacts into the corresponding strength
folders under `results/startup-recovery`, plus the selection artifact at that
root. `python native/startup_recovery_report.py` verifies saved selection,
hashes, coverage, acceptance, fresh seeds and trajectories, then regenerates
the summary and plot. See [the fixed design](../docs/startup-recovery-plan.md).


### Delayed and missing RPM feedback

`python native/rpm_transport_sweep.py --profile delay100_burst200 --strength 0.8`
runs one frozen-controller worker on 64 fresh paired seeds. Profiles are
`immediate`, `delay30`, `delay100`, `loss20`, `burst200`, and
`delay100_burst200`; strengths are 0.8, 1, 1.2. All use stress RPM noise,
both mixers/starts/turn directions, corrected torque and startup braking 8/s.
`recovery.runner(..., adaptive=True, rpm_transport="delay100")` enables transport;
the default `None` preserves the earlier controller behavior.

`python native/rpm_transport_report.py` audits saved results and creates plots.
See [results and limitations](../docs/rpm-transport.md) before using these settings.


### Age-aware RPM compensation

Use `rpm_age_policy="age10"` alongside `adaptive=True`,
`corrected_torque=True`, `startup_braking=8.0` and the chosen `rpm_transport`
in `recovery.runner`. This projects aged telemetry using prior PWM commands
and the nominal motor response model. Default `baseline` preserves history.

`python native/rpm_age_sweep.py --stage evaluation --profile delay100_burst200 --strength 0.8 --selection results/rpm-age/selected.json`
reproduces one held-out worker in the pinned environment.
`python native/rpm_age_report.py` audits data and generates summaries/plots.
See [results, remaining settling failures and model assumptions](../docs/rpm-age.md).
