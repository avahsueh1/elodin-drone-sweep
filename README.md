# Elodin drone parameter sweep

A reproducible rate-control study using the actual Elodin Python SDK, with paired flights before and after a drone mixer sign fix. The full campaign ran on Linux using Elodin 0.21.0 and JAX CPU: **3,136 flights, 10 checks passed**. [Verified run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46221785175).

This uses `World.to_jax` and Elodin's `six_dof` integrator. The native Monte Carlo CLI, Cranelift backend, and hardware have not been validated here.

## Results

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
