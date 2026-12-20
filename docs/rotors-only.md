# Landing on three rotors without a yaw brake

[Interactive study](https://personal-project-blog-nine.vercel.app/rotors-only.html) · [Elodin validation and trial CSV](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/50657078313) · [Simulation code](../rotors_only.py)

The tested fixed-frame controllers recorded zero simultaneous passes. The 12 cm sliding-frame model passed 1,536 of 1,536 simulated flights. That result assumes a mechanical redesign. No test used an auxiliary yaw torque or added yaw drag. No physical device was tested.

## Matched results

All configurations have 1,536 trials. Failed tilt checks and timeouts count against the pass rate. Contact medians use only trials that reached the ground.

| Configuration | Contacts | Spin below 90°/s | All five | Median spin °/s | Groups ≥95% |
|---|---:|---:|---:|---:|---:|
| Original fixed frame | 1,534 | 0 | 0 | 352.2 | 0/12 |
| Faster fixed-frame descent | 1,534 | 0 | 0 | 271.0 | 0/12 |
| Three-motor allocation, fixed frame | 1 | 0 | 0 | 315.9 | 0/12 |
| 9 cm in 1 s | 1,536 | 0 | 0 | 98.8 | 0/12 |
| 10 cm in 1 s | 1,536 | 1,536 | 1,535 | 70.8 | 12/12 |
| 10 cm in 2 s | 1,536 | 1,536 | 1,529 | 82.8 | 12/12 |
| 12 cm in 1 s | 1,536 | 1,536 | 1,536 | 14.4 | 12/12 |

The maximum absolute touchdown spin with 12 cm travel was 15.47°/s. Median downward speed was 0.358 m/s, lateral speed 0.093 m/s, horizontal distance 0.144 m and tilt 3.64°. The sole miss with 10 cm travel over one second was excessive touchdown tilt. For the new allocation without travel, 1,535 trials terminated for tilt over 75°. That row has only one contact and its median is not representative of a successful recovery.

## Method

The original descent waits at least 4.5 seconds after fault detection and requires estimated tilt within 20° before descending. The faster variant waits at least 3.7 seconds and uses a 2.65 m/s downward speed cap instead of 1.45 m/s. Both slow near the ground. The five allocation variants share original descent timing, existing motor response and RPM limits.

In the sliding-frame model, the motor mounts translate together toward the detected failed arm relative to a fixed center of mass. This shortens the leverage of the working motor opposite the failed one. A common translation of parallel upward forces changes roll and pitch moments by the cross product of the translation and total thrust. It has zero direct yaw component. The motor model still computes yaw solely from rotor reaction torques.

For level trim the opposite motor's share of collective lift equals travel divided by the 24 cm arm length. At 12 cm that motor can carry half the load. The two other working motors can each carry a quarter. Their aggregate reaction torque can balance the opposite motor. This avoids building up most of the spin in the first place. The controller estimates the failed arm from gyro increments and RPM. It receives no injected motor label. Zero travel uses the same three-motor allocation to isolate the effect of geometry.

Pilot tuning used seed 47. The evaluation used three fresh seeds (24617, 53267, 91711). For each seed the same 128 starts and noise draws were reused across four failed motor positions and seven configurations. Consistency requires at least 122 of 128 simultaneous passes in each of the 12 seed-by-rotor groups. This is a sample criterion, not a guarantee of future performance.

The quadcopter starts near 10 m in wind. One rotor loses thrust and reaction torque permanently at 8 seconds. At first ground crossing the limits are downward speed ≤0.5 m/s, lateral speed ≤0.5 m/s, horizontal radius ≤1 m, tilt ≤10° and absolute body spin strictly below 90°/s. Tilt over 75° or a timeout at 24 seconds fails the flight. Scores use 100 Hz data.

## Limitations

Travel is prescribed and tracked perfectly. The simulation holds mass and inertia fixed and omits structural motion, mechanical clearance, moving-mass reactions, power, actuator load, backlash and changes to propeller flow. It assumes ideal vertical sensing, exact motor speed readings and one sustained failure. It excludes impact, terrain and landing gear dynamics. The fixed-frame results cover only the tested strategies and do not prove impossibility.

## Reproduction

Use Python 3.13.9 and the dependencies in the [Linux workflow](../.github/workflows/rotors-only.yml). From the repository root run

```sh
python -m pytest -q test_resilience.py test_fault_hover.py test_rotor_out.py test_landing.py test_touchdown_spin.py test_spin_braking.py test_rotors_only.py
python rotors_only.py
python frame_summary.py
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python rotors_only.py --elodin --out results/native-frame
```

NumPy and Elodin used shared control, sensing and propulsion code. The two rigid-body backends agreed on all 10,752 verdicts and event times. Absolute differences in the five contact metrics were below 2e-11 in their corresponding units. The portfolio uses NumPy trial 0 of the first seed for each example at 10 Hz. The CSV field passed records the simultaneous result and approach excludes spin.
