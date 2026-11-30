# Startup recovery and yaw lead

Completed November 29, 2026. **Startup compensation fixes every observed height
failure on the fresh evaluation seeds; yaw lead cuts worst overshoot from 11.18
to 1.69 degrees.** Both mixers give the same pass/fail outcomes. The combined
controller passes all 512 evaluation flights, including both motor starts and
turn directions. These are simulation results within the tested conditions.

## Results

Development selected **startup gain 4 and yaw lead 1.2 seconds**. Both are the
largest candidates in their respective grids, not established optima. All
nonzero startup candidates passed all 64 development cases; gain 4 had the
smallest worst height excursion. The lead sweep reduced worst development
overshoot from 10.25 to 6.57, 2.86, and 0.86 degrees at 0, 0.4, 0.8, and 1.2 s.

Each row below pools the two turn directions, with 64 fresh seed indices per
direction. Height ranges combine both mixers; their rounded values coincide.

| Motor start | Controller | Old mixer passes | Fixed mixer passes | Height range (m) | Worst overshoot (degrees) |
|---|---|---:|---:|---:|---:|
| Stopped | Baseline | 98/128 | 98/128 | 9.33935-10.16559 | 11.18377 |
| Stopped | Recovery only | 128/128 | 128/128 | 9.66345-10.10609 | 11.18250 |
| Stopped | Recovery + yaw lead | 128/128 | 128/128 | 9.66345-10.10845 | 1.68964 |
| Hover thrust | Baseline | 128/128 | 128/128 | 9.80608-10.11373 | 11.18098 |
| Hover thrust | Recovery only | 128/128 | 128/128 | 9.82470-10.11475 | 11.18063 |
| Hover thrust | Recovery + yaw lead | 128/128 | 128/128 | 9.82470-10.11475 | 1.68772 |

Recovery saves 30 stopped-start cases per mixer and introduces no new failures.
Yaw lead preserves those gains and reduces mean peak overshoot from about 9.91
to 0.52 degrees. Mean planned-heading RMS across all evaluation starts/mixers
falls from 5.503 to 1.488 degrees. The recovery-only result shows that startup
compensation does not itself solve yaw overshoot.

All combined flights stay in **9.66345-10.11475 m**, with worst final-second
height error 0.05577 m and vertical speed 0.01411 m/s. Worst destination errors
are 1.199 degrees outbound and 1.678 degrees after return. Every evaluation
yaw task passes, including baseline, and no flight crosses ground. The baseline
failures are height-band violations. No mixer pass/fail changes occur in any of
the 768 matched evaluation pairs; this campaign does not demonstrate a separate
benefit from the mixer fix.

![Pass rates and yaw overshoot](../results/recovery/comparison.png)

[Linux run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46335381007):
**35 tests passed**, followed by the full campaign and audit. Experiment source
commit: `e92fe7c5878565beec48f77dace0c42dd59da55f`. The independent saved-data audit
also passed locally. See [validation](../results/recovery/validation.json),
[frozen selection](../results/recovery/selected.json),
[all evaluation scores](../results/recovery/evaluation.csv),
[paired controller differences](../results/recovery/paired.csv), and
[provenance](../results/recovery/metadata.json).

## Experiment

This extends the drone maneuver planner with optional startup RPM compensation
and planned-acceleration yaw feedforward. The original controller defaults remain
unchanged so earlier experiments remain reproducible.

The [design](recovery-plan.md) was committed before execution. Eight development
seed indices select a startup gain from 0, 1, 2, 4, followed by a yaw lead time
from 0, 0.4, 0.8, 1.2 seconds. A candidate cannot introduce a new failed matched
development case. The first stage minimizes failures and then peak height error;
the second minimizes destination overshoot and then planned-heading RMS error.
The selected settings and their hash are frozen before evaluating 64 fresh seed
indices. No settings are revised using evaluation results.

All flights have disturbed initial pose, body rates, velocity, and height, plus
gyro and altitude measurement noise. Both turn directions, both mixers, and two
motor initializations share the same inputs. Each 90-degree leg lasts 9.37 seconds,
with five-second destination holds. The full flight remains subject to the
9.5-10.5 m height band, final-second height and vertical-speed limits, heading and
yaw-rate limits at both destinations, and tilt/rate/ground checks.

Stopped-motor starts preserve the original zero-RPM state. Hover-thrust starts
initialize rotor RPM, thrust, reaction torque, and PWM consistently to support
weight at the sampled initial tilt. They retain the disturbed velocities and
body rates: these are perturbed hover-thrust starts, not exact hovering.

Startup compensation increases requested RPM in proportion to the gap between
desired RPM and actual root-mean-square rotor RPM. It remains fully active for
0.5 seconds, then fades to zero at one second. Existing PWM limits still apply.
Yaw lead adds `lead_seconds * planned_yaw_acceleration` to the yaw-rate command
before the existing clamp. Heading feedback and rate PID gains stay fixed.

## Evidence and limits

The campaign uses Elodin's `World.to_jax` and `six_dof` integrator on Linux CPU.
It contains 448 development and 1,536 evaluation executions. Signs, mixers, and
controller strategies reuse seed indices, so the pooled executions are not
independent random samples or estimates of real-world failure probability.

The controller still receives true attitude and, for startup compensation,
exact simulated rotor RPM. Altitude and gyro measurements are noisy. There is
no noisy RPM telemetry, attitude estimator, horizontal position hold, wind,
contact model, or hardware validation. Motor strength is nominal in this campaign.
Minimum height is retained at physics rate; maximum height is sampled at control
rate. Full traces are retained only for the combined controller's seed zero and
lowest-height case in each direction/start/mixer cell; the latter is explicitly
a post-run diagnostic selection.

The first launch stopped during development because our hover setup rebuilt
configuration inside JAX compilation. Moving static configuration outside the
compiled path and adding a compiled batched-hover regression check corrected
this application error. That aborted launch did not select settings or run
evaluation flights, and is not an upstream Elodin bug.

Reproduce on the locked Linux environment with:

```sh
python -m pytest native/tests native/vendor/drone/test_util.py -q
python native/recovery.py --out results/recovery-rerun
```

Audit the saved evidence without the SDK with:

```sh
python native/recovery_report.py results/recovery
```

The audit re-derives both selections using development scores only, checks
source/input/selection/trace hashes, verifies fresh seeds and paired inputs,
and cross-checks retained trajectories against recorded scores.
