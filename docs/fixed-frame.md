# Emergency descent with fixed motor mounts

The tracker met all five targets in **1,065 of 1,536 simulated flights (69.3%)**. Only motor 2 loss met the required pass rate across all three batches. Whether another controller could qualify in every group remains open.

[Interactive breakdown](https://personal-project-blog-nine.vercel.app/fixed-frame.html) · [Elodin rerun and CSV](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/50658881855) · [Summary data](fixed-results.json)

## Scoring

At 8 s during a nominal 10 m hover, one rotor permanently loses all thrust and reaction torque. At the first ground crossing, descent speed must be 0–0.50 m/s, lateral speed ≤0.50 m/s, horizontal distance from the origin ≤1 m, tilt ≤10° and absolute body z rate **strictly below 90°/s**. All five must hold together. Tilt above 75°, no descent or no crossing by 24 s counts as failure.

Three fresh noise seeds, four lost motors and 128 flights per combination give 1,536 trials per controller. Within a seed, strategies and motor positions share initial conditions and sensor noise. Consistency requires at least 122/128 passes in **each** group.

| Controller | Contacts | First four | All five | Qualifying groups | Median spin at contact |
|---|---:|---:|---:|---:|---:|
| Earlier flare | 1,531 | 1,528 | 0 | 0/12 | 352.2°/s |
| Plan alone | 303 | 2 | 1 | 0/12 | 85.4°/s |
| Plan with feedback | 1,522 | 1,429 | 1,065 | 3/12 | 88.7°/s |

The replay median excludes 1,233 excess tilt stops. Its low spin among contacts hides frequent loss of control. Feedback also gave up some four-target passes compared with the earlier flare.

| Motor lost with feedback | Seed 18433 | Seed 56113 | Seed 97003 | All five | Median spin at contact |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0/384 | 99.6°/s |
| 2 | 127 | 126 | 128 | 381/384 | 86.0°/s |
| 3 | 109 | 106 | 111 | 326/384 | 88.5°/s |
| 4 | 116 | 121 | 121 | 358/384 | 88.9°/s |

With feedback, 14 trials stopped for tilt. Among 1,522 contacts, 388 missed spin, 65 missed distance, 23 missed descent speed, 12 missed tilt and none missed lateral speed. A contact can miss multiple targets. With motor 1 out, 363 flights met the first four limits, yet every flight missed spin. Distance caused 42 misses for motor 3 and 23 for motor 4.

## Controller and limitations

The existing detector identifies the arm from gyro changes and measured motor speeds. Tracking begins at the alarm and assumes complete loss. The controller never receives the injected motor index. It uses the existing horizontal estimates, ideal vertical channel, attitude estimate at detection, gyro and RPM. After detection it propagates attitude with the current gyro sample to avoid delayed corrections during rapid tilts.

The optimizer uses the mean estimated state per arm at 8.02 s from 64 development flights with seed 47 and renormalizes the quaternion. The four selected 3.45 s plans use 50 ms command intervals and 10 ms integration. The objective trades terminal position, velocity, attitude and rates against control variation. Soft costs allow the first arm plan to exceed the spin target. Development experiments varied duration, terminal costs, motor margins and feedback weights before the three evaluation seeds were run.

The tracker linearizes each path with central differences and solves a finite-horizon linear quadratic regulator problem. It penalizes changes more heavily near rotor speed limits. At 100 Hz it adjusts the three planned speeds and clips them to the original range. The last reference and gains are held if the plan ends before contact. Replay uses the same alarm and plans with zero gains. Frame, inertia, 100 ms motor time constant, speed limits and simulator are unchanged. There is no added yaw torque, rotational drag or moving mount.

The plans assume the benchmark wind, gust and approximate detection time. The median peak tilt was 72.2° with feedback and the median combined roll and pitch rate at contact was 145.4°/s. The model ends at first crossing. A pass says nothing about propeller clearance, impact loads or ground stability. No aircraft was flown.

## Reproduce

From the project Python environment, run

```sh
python -m pytest -q test_fixed_feedback.py
python fixed_feedback.py
python fixed_summary.py
```

The default run writes trials.csv, sample traces in tracks.npz and summary.json under results/fixed-frame-control. The summary expects 128 trials per cell. To re-solve the plans separately, install CasADi 3.8.2 and run `python plan_fixed.py`. It writes regenerated.json using the saved nominal starts and plan lengths. All four sequences reproduced exactly on the development machine. Solver results may vary across platforms.

The [Linux workflow](../.github/workflows/fixed-frame-control.yml) runs the tests and `python fixed_feedback.py --elodin` with Elodin 0.21.1 and JAX CPU x64. Across all 4,608 paired rows, NumPy and Elodin agreed on identities, stop reasons, alarm, descent and end times, first-four flags and overall pass flags. They share the controller, scoring logic and model assumptions.
