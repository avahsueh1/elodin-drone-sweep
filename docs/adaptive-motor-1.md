# Replanning the motor 1 descent at the alarm

[Interactive results](https://personal-project-blog-nine.vercel.app/adaptive-descent.html) · [Elodin validation and CSV](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/50692692699) · [Earlier four-motor study](fixed-frame.md)

**242 of 384** original motor 1 trials passed all five targets after replanning, compared with zero for the earlier controller. **223 of 384** passed on fresh seeds with the same settings. All 768 adaptive trials reached first contact. No batch reached the consistency target of 122/128. The study covers motor 1 only.

| Noise seed | Spin below 90°/s | All five | Median spin at contact |
|---|---:|---:|---:|
| 18433 | 91/128 | 89/128 | 89.60°/s |
| 56113 | 82/128 | 78/128 | 89.60°/s |
| 97003 | 76/128 | 75/128 | 89.60°/s |
| Original total | 249/384 | 242/384 | 89.60°/s |
| 31691 | 78/128 | 76/128 | 89.60°/s |
| 64123 | 77/128 | 74/128 | 89.60°/s |
| 82009 | 74/128 | 73/128 | 89.60°/s |
| Fresh total | 229/384 | 223/384 | 89.60°/s |

## Same frame, same test

Motor 1 permanently loses thrust and reaction torque at 8 s in a nominal 10 m hover with a gust. Paired cases share the original initialization, noise, wind, detection logic, pre-alarm control, motor speed curve, 100 ms motor time constant, inertia and fixed mounts. The simulation applies no additional yaw moment or drag. The alarm comes from the existing gyro and RPM monitor. The replan is triggered by the detected arm, never by the simulator's injection flag.

The five limits apply simultaneously at the first simulated ground crossing after descent begins. A tilt over 75° or no crossing by 24 s counts as a failure. Values below are medians among contacts on the original seeds. Misses can overlap.

| Quantity | Limit | Fixed plan with feedback | Adaptive | Adaptive misses |
|---|---:|---:|---:|---:|
| Downward speed | 0–0.50 m/s | 0.277 | 0.465 | 3 |
| Horizontal speed | ≤0.50 m/s | 0.164 | 0.480 | 2 |
| Distance from origin | ≤1 m | 0.526 | 0.709 | 21 |
| Tilt | ≤10° | 6.4° | 9.8° | 1 |
| Absolute body z rate | <90°/s | 99.6°/s | 89.6°/s | 135 |

The earlier controller met the first four targets 363 times. The adaptive controller did so 359 times. Seven original flights and six fresh flights were below the spin limit but missed another target. Fresh baseline flights included one tilt stop. Neither baseline set passed all five in any trial.

## How it works

1. At the first motor 1 alarm, fit the estimated motion to the last 2.15 seconds of buffered telemetry. Gyro increments and RPM indicate the recent loss. A regularized least-squares fit matches the simulator's vertical-speed history while propagating the known wind and motor model. Integrate the inferred horizontal velocity and average offsets from the existing horizontal estimate. If the fit residual exceeds 1e-12 m/s, also try 0.90 seconds and keep the better fit.
2. For a finite estimate with vertical residual below 1e-11 m/s, use CasADi and IPOPT to solve a 3.55 s trajectory. The checked-in motor1_guess.json contains the state and control initialization from a nominal development solve. It remains fixed across trials. The optimizer uses the current state and alarm time, 50 ms command intervals and the original 10 ms dynamics. The terminal constraints allow little margin. The cost penalizes predicted squared spin above the level corresponding to 89.6°/s and also favors a smaller radius and less variation in motor commands.
3. If the solve fails or predicts at least 89.95°/s, also try 3.75 s. Choose the successful solution with lower predicted spin. Even when both predictions exceed the target, the better plan is scored in the simulator. There is no selection using actual outcomes.
4. Execute the chosen sequence once, holding the final command if needed. This adapts at detection only. The earlier feedback controller remains the fallback for an inadequate estimate or failed solves. Original trials used the shorter plan 283 times, longer plan 97 times and fallback 4 times. Fresh trials used them 263, 115 and 6 times respectively. Fallback trials stay in the totals.

## Important limitations

The optimizer runs while simulation time is paused. It relies on exact RPM, ideal vertical measurements, a known wind schedule and an accurate dynamics model. The tight fit threshold would be inappropriate for ordinary noisy measurements. The run has no onboard timing budget, impact dynamics, propeller clearance or ground stability model. Median peak tilt reached 74.6°, close to the abort limit. Median combined roll and pitch rate at contact rose from 158°/s to 228°/s. These are offline benchmark results, with no physical flight tests.

## Reproduce

From the project environment with NumPy and pytest installed, run

```sh
python -m pip install casadi==3.8.2
python -m pytest -q test_adaptive_motor.py
python adaptive_motor.py
python adaptive_motor.py --seeds 31691 64123 82009 --out results/adaptive-motor-1/holdout
python adaptive_summary.py
```

The two commands write paired trials.csv files. The summary script checks the 128-case batches and writes summary.json for the chart. Use [the Linux workflow](../.github/workflows/adaptive-motor-1.yml) for Elodin 0.21.1 with JAX CPU x64. In the original comparison, all 768 NumPy and Elodin rows matched on trial identity, alarm and end times, plan length, outcome and both pass flags. The largest spin difference was under 0.000001°/s. Fresh seeds were evaluated in NumPy only. The backends share the same model assumptions and scoring code.
