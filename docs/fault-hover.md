# Fault-tolerant hover

[Interactive comparison](https://personal-project-blog-nine.vercel.app/fault-hover.html) · [Verified Elodin job and CSV](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/50546342401)

I ran 20 cases over the same 256 starts and noise draws (seed 181226). With any one rotor at half thrust, the original allocator passed 0/1,024 and the adaptive controller passed 1,024/1,024. These are repeated measurements on 256 matched starts. Quarter output and total loss were tested on rotor one only.

| Case | Passed / 256 | Early stops | Median peak radius from 8 s (m) |
|---|---:|---:|---:|
| healthy | 256 | 0 | 0.395 |
| monitor | 256 | 0 | 0.395 |
| weak_fixed | 255 | 0 | 0.566 |
| weak_auto | 256 | 0 | 0.406 |
| half_fixed | 0 | 0 | 2.364 |
| half_auto | 256 | 0 | 0.423 |
| delay250 | 256 | 0 | 0.481 |
| delay750 | 256 | 0 | 0.724 |
| low_estimate | 256 | 0 | 0.393 |
| high_estimate | 256 | 0 | 0.545 |
| quarter_fixed | 0 | 256 | 25.785 |
| quarter_auto | 48 | 189 | 23.259 |
| loss_fixed | 0 | 256 | 2.521 |
| loss_auto | 0 | 256 | 2.582 |
| half_m2_fixed | 0 | 0 | 1.370 |
| half_m2_auto | 256 | 0 | 0.385 |
| half_m3_fixed | 0 | 0 | 2.080 |
| half_m3_auto | 256 | 0 | 0.417 |
| half_m4_fixed | 0 | 0 | 1.242 |
| half_m4_auto | 256 | 0 | 0.387 |

## Estimation and allocation

At 100 Hz the monitor predicts roll and pitch torque from RPM. It subtracts the torque inferred from noisy gyro increments and the gyroscopic term, then smooths both residual and thrust with a weight of 0.1. Each rotor has a distinct roll/pitch moment arm. Projecting the filtered residual onto these arms estimates the lost force. The first projection over 0.38 N latches the corresponding rotor for this persistent single-fault model. The monitor sees no injected fault label or onset time. In this sample it identified every injected fault, with no alarms in healthy cases. Median detection time for half output on motor one was 40 ms.

The estimated remaining fraction is one minus lost force divided by predicted force, bounded to [0.05, 1]. Commanded thrust is divided by that fraction. When necessary the allocator shifts thrust along the yaw axis to keep lift, roll and pitch unchanged within motor limits. If no such shift exists, it clips the individual commands. The floor avoids division by zero. It cannot recover lost physical capacity. The delay tests postpone activation by 250 or 750 ms while estimation continues. The bias tests shift the efficiency estimate by ±0.10 before bounding.

## Evaluation

The fault starts at 8 s during windy 24 s hover with GPS available. Passing requires 10 ± 0.5 m altitude throughout and horizontal radius ≤0.75 m for the last five seconds. Ground contact and tilt over 75° terminate a trial and count as failures. Peak radius is measured through termination, so early stops can hide later drift. Ignore padded replay frames after stop_s. All 5,120 NumPy and Elodin verdicts, alarm times, rotor identifications and stop times agreed. Peak radius differences were below 2e-13 m. Both backends share control and sensing code.

The study assumes exact RPM and inertia, ideal altitude and vertical velocity, no external body moments and a single persistent efficiency change. These conditions favor identification. The controller has no independent heading criterion or automatic fault reset. This is a simulation study only.

## Reproduce

Use Python 3.13.9 with NumPy 2.3.4. For Linux SDK execution follow the pinned environment in [.github/workflows/fault-hover.yml](../.github/workflows/fault-hover.yml). Run from the repository root.

```sh
python -m pytest -q test_fault_hover.py test_resilience.py
python fault_hover.py
python hover_summary.py
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python fault_hover.py --elodin --out results/fault-native
```

The default report data is written to results/fault-hover. The replay contains 10 Hz tracks (position, wxyz quaternion, estimated XY) and telemetry (applied efficiency estimate and four motor speeds in RPM). The committed summary contains the NumPy scores and trial 0 horizontal distances in meters at 0.1 s intervals. The portfolio uses that same trial for every comparison.
