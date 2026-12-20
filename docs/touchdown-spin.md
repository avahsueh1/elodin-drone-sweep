# Reducing spin at first ground contact

[Interactive comparison](https://personal-project-blog-nine.vercel.app/touchdown-spin.html) · [Elodin validation and trial CSV](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/50579194677) · [Experiment](../touchdown_spin.py)

Shortening the descent reduced median absolute body-axis spin from 352.1 to 277.9 degrees per second. Spin fell in every one of the 1,024 matched comparisons. It continued to build during descent, so the reduction came from earlier contact. All flights with the original physics exceeded the experimental 90 degree per second target.

## Controller timing with unchanged physics

Each setting was evaluated on 256 starts for each of four failed rotor positions. All flights reached the ground. The five inclusive limits at contact are 0.5 m/s downward, 0.5 m/s sideways, 1 m from target, 10 degrees tilt and 90 degrees per second of absolute rotation about the body z axis.

| Strategy | Median time from loss to contact (s) | Median spin (°/s) | First four limits | Spin limit | All five |
|---|---:|---:|---:|---:|---:|
| Original | 12.87 | 352.1 | 1,024 | 0 | 0 |
| Earlier start | 11.80 | 324.5 | 1,023 | 0 | 0 |
| Shorter descent | 10.04 | 277.9 | 1,013 | 0 | 0 |

The shorter descent changed the minimum wait from 4.5 to 3.7 seconds and the downward speed cap from 1.45 to 2.4 m/s. The earlier start changed only the minimum wait to 1.5 seconds. Each profile waits for estimated tilt within 20 degrees and uses the same near-ground slowdown as the [previous study](emergency-landing.md). In the shorter descent, 11 flights exceeded the lateral speed limit. Two of those also missed the distance limit. Median lateral speed rose from 0.096 to 0.183 m/s. Median peak displacement was 6.56 m. The 21% spin reduction compares two medians on the new evaluation set.

## Model sensitivity, separate from controller timing

These scenarios add an uncalibrated yaw torque equal to −k ωz |ωz|, with ωz in rad/s and k in N m per (rad/s)². It acts throughout each flight, including before the failure. All use the original descent timing. For timed steering, a two-second ramp beginning 3.7 seconds after the alarm sets a minimum weight for position control. Other rows use the original spin-dependent feedback schedule.

| Setting | k | Median spin (°/s) | Median lateral speed (m/s) | First four limits | Spin limit | All five |
|---|---:|---:|---:|---:|---:|---:|
| Light | 0.005 | 220.6 | 0.153 | 1,023 | 0 | 0 |
| Strong | 0.040 | 89.3 | 1.032 | 3 | 1,014 | 3 |
| Strong + timed steering | 0.040 | 90.1 | 1.406 | 2 | 401 | 0 |
| Highest | 0.050 | 80.3 | 1.648 | 0 | 1,024 | 0 |

The coefficients are hypothetical. Three passes in one modified model cannot establish safe landing capability. The simulation assumes a persistent single loss of thrust and reaction torque at 8 s, fixed wind and gust profiles, exact RPM, ideal vertical sensing and no impact or landing gear physics. Ground contact is scored on the first 100 Hz step at or below zero altitude. Tilt above 75 degrees stops a trial. There is a 24 s timeout.

## Reproduction and checks

Development used seed 47 for timing and damping sweeps. The evaluation used seed 90210 and matched initial conditions and sensor noise across all seven settings. NumPy and Elodin shared the controller and sensor model. All 7,168 outcomes and event times agreed. The absolute differences across the five contact metrics were below 2e-11 in their respective units.

Use Python 3.13.9 and the [Linux workflow](../.github/workflows/touchdown-spin.yml) dependencies. Run from the project root.

```sh
python -m pytest -q test_resilience.py test_fault_hover.py test_rotor_out.py test_landing.py test_touchdown_spin.py
python touchdown_spin.py
python spin_summary.py
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python touchdown_spin.py --elodin --out results/native-spin
```

The portfolio uses results/touchdown-spin/summary.json. Time series show the same example, trial 0, for each rotor at 10 Hz. Ignore samples after termination in the raw track archive. In the CSV, approach covers the first four limits and passed covers all five.
