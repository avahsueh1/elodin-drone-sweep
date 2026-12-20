# Repeated planning after loss of motor 1

[Interactive comparison](https://personal-project-blog-nine.vercel.app/continuous-descent.html) · [Elodin trials and workflow logs](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/50695736627) · [Summary data](continuous-results.json)

The 95% target requires **122 or more passes in each of six 128-flight batches**. There were 768 paired cases per setup, or 3,072 simulations in total. The same six seeds were used in the [earlier alarm-only study](adaptive-motor-1.md). They vary noise and initial conditions. They do not test new wind schedules, failure times or other failed motors.

| Setup | All five | Below 90°/s at contact | Qualified batches | Fallbacks | Contact count |
|---|---:|---:|---:|---:|---:|
| Original, once | 465/768 | 478 | 0/6 | 10 | 768 |
| Original, repeated | 465/768 | 475 | 0/6 | 10 | 768 |
| 145° and retuned plan, once | 763/768 | 766 | 6/6 | 1 | 766 |
| 145° and retuned plan, repeated | 765/768 | 767 | 6/6 | 1 | 767 |

| Seed | Original once | Original repeated | 145° once | 145° repeated |
|---|---:|---:|---:|---:|
| 18433 | 89 | 90 | 127 | 127 |
| 56113 | 78 | 79 | 128 | 128 |
| 97003 | 75 | 75 | 128 | 128 |
| 31691 | 76 | 75 | 128 | 128 |
| 64123 | 74 | 73 | 127 | 128 |
| 82009 | 73 | 73 | 125 | 126 |

## Interpreting the comparison

The 145° setup with repeated updates passed 383/384 original cases and 382/384 repeat cases. It cleared 95% in every batch. Switching from one plan to repeated updates added two passes to that setup. For the original hover, repeated updates rescued three cases and lost three, leaving 465 passes with either method. The heading change and its retuned initial plan accounted for nearly all the difference.

Three trials missed with the 145° setup and repeated updates. Seed 18433, trial 8 fell back after a poor fit and exceeded 75° tilt. On seed 82009, trial 26 contacted at 10.44° and trial 107 reached 0.50143 m/s horizontally. Every contact cleared the spin limit. Trial numbering starts at zero.

I compared all 768 original-hover alarm-only flags with the earlier study and found no differences. I also checked 2,048 rows from seeds 18433, 56113, 97003 and 31691 in NumPy. Alarm and end times, plan lengths, update counts, outcomes and both pass flags agreed with Elodin. Both runs share the controller, scoring code and model assumptions.

## What changed

- **Once** uses a single nonlinear optimization at the first motor 1 alarm. It issues commands in 50 ms blocks. The original hover setup calls the earlier planner unchanged.
- **Repeated** begins with the identical alarm solution and revises the remaining sequence every 150 ms. Each update predicts the state at ground contact over the remaining planned duration, differentiates it with CasADi and proposes a damped Gauss–Newton correction to all remaining commands. The time horizon shrinks as commands are applied. A bounded line search checks predicted tilt at control knots and accepts a reduction in weighted terminal error. The simulator checks the actual tilt at every 10 ms integration step.
- **145° setup** uses a fixed heading setpoint throughout healthy hover. The existing motors turn the drone via the stock mixer. The controller never receives the failure time or injected motor index. The response to an alarm is designed specifically for motor 1. Facing a different direction changes the wind relative to the remaining arms. The initial optimizer also uses a different nominal warm start, a 3.45 s or 3.60 s horizon, and tighter speed, tilt and radius targets. The heading and initial tuning changed together. This experiment cannot separate their individual contributions.
- The original setup uses a 3.55 s or 3.75 s horizon. Exact attitude and angular motion are not fed back by the simulator. Both setups fit a state to the buffered telemetry with the earlier observer. At high yaw angles the estimator can retry shorter windows if the fit fails. Unsuitable fits and solver failures fall back to the fixed-frame tracking controller and stay in the denominator.
- Between updates the model propagates the fitted state. It uses fresh readings of altitude, vertical velocity and RPM, and smooths horizontal corrections from the 5 Hz GPS fixes. It holds the last command if the plan ends before contact.

## Scoring and margins

The original fixed frame, thrust and RPM limits, 100 ms motor time constant and model inertia are unchanged. There is no extra yaw brake, drag or hardware. The drone starts near a 10 m hover. At 8 s motor 1 permanently loses thrust and reaction torque. Excess tilt above 75°, no descent or no ground crossing by 24 s counts as failure. All five tests apply at the same first ground crossing. The table gives medians over contacts only.

| Metric | Limit | Original once | Original repeated | 145° once | 145° repeated |
|---|---:|---:|---:|---:|---:|
| Descent speed (m/s) | 0–0.50 | 0.465 | 0.465 | 0.380 | 0.360 |
| Horizontal speed (m/s) | ≤0.50 | 0.480 | 0.475 | 0.399 | 0.399 |
| Distance (m) | ≤1 | 0.724 | 0.721 | 0.120 | 0.126 |
| Tilt (°) | ≤10 | 9.8 | 9.7 | 8.9 | 8.9 |
| Absolute body z rate (°/s) | <90 | 89.6 | 89.6 | 81.7 | 81.7 |
| Combined roll/pitch rate (°/s) | Unscored | 228.8 | 228.7 | 156.2 | 157.2 |

For the 145° setup with repeated updates, the median peak tilt was 73.4° and the median number of updates was 22. At least one revision changed a command in 767 flights. Fast roll and pitch rates can persist even at a small tilt. This model stops at first contact and omits impact dynamics and ground stability.

## Reproduce

Install the project dependencies and CasADi 3.8.2. Run from the repository root.

```sh
python -m pytest -q test_continuous_motor.py
python continuous_motor.py --seeds 18433 56113 97003 --out results/continuous-motor-1/original
python continuous_motor.py --seeds 31691 64123 82009 --out results/continuous-motor-1/repeat
python continuous_summary.py results/continuous-motor-1/original/trials.csv results/continuous-motor-1/repeat/trials.csv
```

These commands use NumPy. The published tables use the [two Linux workflow jobs](../.github/workflows/continuous-motor-1.yml) with the --elodin flag, Elodin 0.21.1 and JAX CPU x64. The CSV includes alarm time, plan length in 50 ms blocks, number of revisions attempted, cumulative size of command changes, termination reason and all contact measurements.

This is an offline benchmark. The solver runs while simulation time is paused and assumes the scheduled wind, exact RPM and ideal vertical readings. The update interval is simulated time. No hardware, real-time deadline or generalization across motors was tested.
