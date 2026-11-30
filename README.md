# Elodin drone parameter sweep

A reproducible rate-control study using the actual Elodin Python SDK, with paired flights before and after a drone mixer sign fix. The full campaign ran on Linux using Elodin 0.21.0 and JAX CPU: **3,136 flights, 10 checks passed**. [Verified run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46221785175).

This uses `World.to_jax` and Elodin's `six_dof` integrator. The native Monte Carlo CLI, Cranelift backend, and hardware have not been validated here.

## Actual editor clip

[Watch/download the 15-second drone turn-and-return clip](results/editor-maneuver/drone-turn-return-discord.mp4).
Recorded in the actual Elodin editor, with yaw and altitude plots, at labeled
2x replay. This nominal, noise-free demonstration stays at 9.861-10.032 m.
[Reproduction and verification](docs/editor-maneuver.md).

## Latest: age-aware RPM compensation

Tuned on separate development seeds, then froze the 10 ms age transition and
ran 18,432 paired old/new native flights on 64 fresh seed indices. All 9,216
new-controller flights stayed within 9.598-10.340 m; full passes improved from
8,046 to 9,200 with no new failures. Sixteen outage cases still miss the speed
settling limit. Both mixers had identical outcomes across motor strengths.
[Report, assumptions and comparison plot](docs/rpm-age.md).

## Delayed and missing RPM feedback

Tested 9,216 native flights on 64 fresh paired seed indices with frozen control,
both mixers and 0.8/1/1.2 motor strengths. A 30 ms delay and random 20% packet
loss passed all flights; 100 ms delay and recurring outages exposed height and
settling failures. Combined faults reached 13.192 m. Both mixers had identical
pass/fail outcomes. [Report and plots](docs/rpm-transport.md).

## Weak-motor startup recovery

The [startup recovery study](docs/startup-recovery.md) tunes early downward-speed
braking on separate development seeds, freezes gain 8, and evaluates 64 unseen
seed indices. The selected controller passes **3,072/3,072** noisy-RPM flights
with both mixers and 0.8x/1x/1.2x motor strengths, versus 3,028/3,072 previously.
Height stays at **9.648-10.446 m** including startup. All 44 failures are rescued,
with no newly failed cases. **45 tests and the saved-data audit pass.**

## Fresh validation of corrected torque physics

The planner now offers corrected torque physics. A [9,216-flight paired study](docs/torque-validation.md)
uses 64 fresh seed indices and frozen controls. Corrected-model passes are
1,440/1,536 at 0.8x motor strength and 1,536/1,536 at both 1x and 1.2x.
Both mixers have identical pass/fail outcomes. The fix saves 18 strong-motor
cases but introduces eight weak-motor failures. All remaining failures are weak
stopped starts; startup recovery is the next controller milestone. 44 tests pass.

## Upstream reaction-torque bug found

The [overshoot investigation](docs/overshoot-investigation.md) found that the
original drone physics halves fitted motor reaction torque by reusing normalized
mixer weights. [Upstream PR #1019](https://github.com/elodin-sys/elodin/pull/1019)
corrects this and adds regression tests. The worst selected replay improves
from 11.282 m to 10.265 m without controller changes. Eight tests pass on both
SDK 0.21.0 and 0.21.1; full source build was blocked by runner disk space.
The weak-motor startup dip remains. This is a targeted replay, not fresh-seed validation.

## Adaptive motor-strength compensation

The [9,216-flight fresh-seed comparison](docs/strength-compensation.md) improves
complete passes from **1,536/4,608 to 4,506/4,608** with online strength estimation.
Both mixers have identical pass/fail outcomes. All adaptive flights settle near
10 m, but 102 still leave the 9.5-10.5 m band during transients. Noisy-RPM-only
passes are 3,000/3,072. **44 tests pass**; settings were frozen after development.

## Noisy RPM feedback and motor-strength mismatch

The [4,608-flight evaluation](docs/rpm-strength.md) keeps the recovery controller
frozen and uses 64 fresh paired seeds. At nominal motor strength, all **1,536
flights pass**, including both RPM-noise levels and both mixers; height remains
9.629-10.164 m. Unknown 20% weaker or stronger motors fail altitude acceptance
in every flight, even with exact RPM. All yaw tasks pass, with no ground crossings
or mixer pass/fail changes. **39 tests pass**. Capped altitude integration and
an unchanged nominal thrust model leave persistent height offsets.

## Startup recovery and reduced yaw overshoot

The [recovery and yaw-lead experiment](docs/recovery.md) completed **1,984
executions and 35 passing tests**. Settings selected on eight development seeds
were frozen before evaluation on 64 fresh seeds. Stopped-motor starts improve
from **98/128 to 128/128 passes per mixer**; hover-thrust starts remain 128/128.
The combined controller passes all 512 evaluation cases, keeps height between
9.663 and 10.115 m, and cuts worst yaw overshoot from 11.18 to 1.69 degrees.
No mixer pair changes pass/fail outcome. Startup compensation assumes exact
simulated rotor RPM; this is not hardware or imperfect-RPM-telemetry validation.

## Disturbed-start and sensor-noise evaluation

A [388-flight evaluation](docs/altitude-robustness.md), with **32 tests passing**,
keeps the controller frozen. Noise-only flights pass 64/64 per mixer. Disturbed
starts pass 48/64 per mixer, with or without noise: some flights dip below the
9.5 m lower bound. Worst height is 9.416 m. Every yaw task and final altitude
settling window passes; no mixer pair changes pass/fail outcome. Startup recovery
remains the weak point, and true attitude is still supplied to the controller.

## Nominal altitude hold at 10 m

The [altitude-hold milestone](docs/altitude-hold.md) passes the +/-90° turn and
return with both mixers: **4/4 flights, 29 tests passed**. Height stays between
9.554 m and 10.096 m, including stopped-motor startup, and finishes at 10.001 m.
Both destinations retain final heading errors below 0.86°. This replaces the
previous large climb with altitude feedback; it remains a deterministic,
noise-free nominal demonstration, with no horizontal position hold.

## First yaw maneuver milestone

The [first application milestone](docs/maneuver-milestone.md) completes a 90°
turn and return in both directions with both mixers: **4/4 planned flights pass,
27 tests pass**. It extends the requested two-second leg to 9.37 seconds based
on the motor-model limits. Final destination errors are about 0.64°.

This is a yaw-control demonstration: fixed throttle produces a large climb
from 10 m to 179 m. The abrupt baseline also passes and has less overshoot;
altitude hold and better transient control are the next milestones.

## Torque-limited yaw command shaping

A [9,216-flight fresh-seed experiment](docs/yaw-shaping.md), with **21 tests
passing**, found that causal yaw slew limits made the original rapid reversals
worse. Failures rose from 2,048 to 2,542 (full torque limit) or 2,706 (half limit)
per 3,072 flights. The half-limit strategy passed every flight against its own
smoothed reference, showing why that easier score must be reported separately.
The fixed mixer still improved roll/pitch tracking in every paired flight and
prevented some added failures. Original controller defaults remain unchanged.

## Response-aware tuning objective

A [revised-objective evaluation](docs/yaw-objective-v2.md) completed **9,216 new
flights on 64 fresh seeds per case**, with **18 checks passing**. Penalties and
hard constraints reject the earlier low-response setting. The new selection
preserves every baseline pass/fail outcome, avoiding the 68 extra failures
the previous selection causes on these same seeds. Yaw-error improvements
are only about 0.03-0.06% where gains change; rapid reversals remain unresolved.
The corrected mixer still improves roll/pitch tracking at identical gains.
Original controller defaults remain unchanged.

## Yaw gain retuning and held-out evaluation

A [15,168-flight tuning study](docs/yaw-tuning.md) completed with **16 checks
passing**: 10,560 training flights and 4,608 held-out evaluations. Searching yaw
P/I/D separately per strength selected the same low-P setting at every strength.
It lowered average normalized yaw error slightly, but caused 66 additional
tracking failures across both mixers. Response diagnostics show substantial
under-response, so these experimental gains are **not adopted as defaults**.
The corrected mixer continued to improve roll/pitch tracking at identical gains.

## Yaw amplitude, dwell time, and motor strength

The [2,560-flight amplitude/dwell/strength experiment](docs/yaw-envelope.md)
completed with **13 checks passing**. Longer holds improve settling; stronger
motors help long-hold tracking but do not uniformly improve rapid reversals
with unchanged controller gains. At 0.65x strength every trial crossed ground.
At Â±0.4 rad/s with eight-second holds, nominal or stronger motors passed 16/16
in both mixer variants. The fix improved mean roll/pitch tracking in all 64
airborne cells, but one borderline trial changed from pass to fail.

![Yaw dwell and motor strength](results/yaw-envelope/dwell_response.png)

## Follow-up: explaining yaw failure and mixer behavior

A separate [320-flight diagnostic experiment](docs/mixer-followup.md) and 882
identical-input mixer evaluations completed with **12 checks passing**.
The original one-second yaw reversals are faster than the model can deliver:
even its optimistic nominal torque bound requires 3.87 seconds. Reducing yaw
commands to Â±0.2 rad/s makes all 32 paired trials pass in both variants.

The fix primarily preserves roll/pitch allocation under excess yaw demand.
For original stress at nominal settings, roll/pitch RMS improves 4.64%, while
ticks with common allocation scaling fall from 79.12% to 0.88%. Held-yaw trials
show the tradeoff: better roll/pitch but slightly worse yaw tracking. These
new results use fresh seeds and do not replace the original campaign below.

## Original paired sweep results

Seven PID multipliers x seven motor-strength multipliers x 16 seeds x two six-second maneuvers x two mixer variants. Every before/after pair shares its initial conditions and gyro noise. The thresholds and maneuvers were fixed before inspecting results.

| Maneuver | Failures before | Failures after | Changed pass/fail outcomes |
|---|---:|---:|---:|
| Pitch | 265 / 784 | 265 / 784 | 0 |
| Alternating yaw with roll/pitch | 784 / 784 | 784 / 784 | 0 |

The fix did **not** improve pass/fail outcomes on this grid. Among the 560 paired flights per maneuver with no ground crossing in either variant, mean roll/pitch RMS error fell from 0.159603 to 0.159467 rad/s for pitch (0.085%), and from 0.092277 to 0.090683 rad/s for yaw stress (1.727%). Some individual flights worsened. These descriptive averages apply to a selected subgroup; they are not evidence of a general safety improvement or statistical significance.

Every yaw-stress flight exceeded the 0.25 rad/s total rate-error threshold. That makes this particular binary metric uninformative about small improvements. The nominal pitch cell had 0/16 failures in both variants. With only 16 seeds, the pointwise 95% Wilson upper limit for 0 failures is still about 19.4%.

![Before/after failure maps](results/native/failure_maps.png)
![Paired tracking changes](results/native/tracking_changes.png)

The cyan line interpolates the empirical 50% failure level, not a confidence boundary. Shared randomness correlates cells; grid totals are not real-world failure probabilities. See [gain slices](results/native/gain_slices.png), [raw trials](results/native/trials.csv), [paired differences](results/native/paired.csv), [metadata](results/native/metadata.json), and [validation notes](docs/native-validation.md).

## Reproduce

Use Python **3.13.9** on a supported Linux host (validated on Ubuntu 24.04 x86-64):

```sh
python -m venv .venv-native
source .venv-native/bin/activate
python -m pip install -r native/requirements-lock.txt
python -m pytest native/tests native/vendor/drone/test_util.py -q
python native/run.py --out results/native-rerun
```

Add `--quick` for 144 flights. Use a separate output folder to preserve the checked-in results. The GitHub Actions **Native Elodin experiment** workflow also accepts a manual `full` run. [Detailed design and source pin](native/README.md).

Control runs at 300 Hz and physics at 900 Hz. Throttle stays at 0.4, starting height averages 10 m, and the outer attitude controller is bypassed. Failure means ground crossing, tilt above 75 degrees, or total body-rate RMS error above 0.25 rad/s after the first second. Nonfinite states invalidate the run. There is no altitude hold, MEKF update, wind, contact model, or hardware data. Weak motors can fail simply because fixed throttle cannot support weight.

## Upstream contributions

- [Drone test CI, PR #1016](https://github.com/elodin-sys/elodin/pull/1016): adds the drone test directory to the existing Python examples pipeline.
- [Mixer sign fix, PR #1014](https://github.com/elodin-sys/elodin/pull/1014): replaces numeric truthiness with a positive-sign comparison when choosing yaw headroom.
- [SDK package metadata, PR #1013](https://github.com/elodin-sys/elodin/pull/1013).

These are submitted contributions, not claims of upstream acceptance. The experiment retains an unmodified upstream snapshot and applies the mixer fix in memory to isolate the change.

The original **5,408-flight NumPy fallback** remains in `results/full`, with its [original methods and results](docs/fallback.md). It is a different model and noise setup; these campaigns do not establish numerical parity.
