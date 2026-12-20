# Simulated yaw braking after complete rotor loss

[Portfolio comparison](https://personal-project-blog-nine.vercel.app/spin-braking.html) · [Elodin validation and trial CSV](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/50654382299) · [Model](../spin_braking.py)

The original drone and a rotor-only redistribution each recorded zero five-target passes. A hypothetical extra source of yaw torque raised the pass rate to 97.9% in simulation. This is a sensitivity experiment. It does not demonstrate a brake design, a firmware fix for the original aircraft or a safe real-world landing.

## Evaluation

| Setting | All five / 1,536 | Below 90°/s | Median spin at contact | Weakest group / 128 |
|---|---:|---:|---:|---:|
| Original descent | 0 | 0 | 352.1°/s | 0 |
| Rotor adjustment only | 0 | 0 | 351.8°/s | 0 |
| Added brake | 1,504 | 1,534 | 80.1°/s | 122 |
| Added brake delayed 50 ms | 1,517 | 1,531 | 83.2°/s | 122 |
| Brake limited to 0.99 N·m | 1 | 3 | 100.7°/s | 0 |

The consistency requirement was selected before evaluation. At least 95% of each 128-flight group had to meet all five targets simultaneously. Each of three seeds (17303, 40427 and 81971) generated 128 starts reused across four failed-rotor positions and five conditions. Pilot tuning used a separate seed, 47. The counts below cover every trial in the main assisted condition.

| Seed | Rotor 1 | Rotor 2 | Rotor 3 | Rotor 4 |
|---|---:|---:|---:|---:|
| 17303 | 128 | 127 | 125 | 124 |
| 40427 | 127 | 127 | 126 | 125 |
| 81971 | 124 | 123 | 126 | 122 |

Two trials in every condition stopped for excessive tilt. Those count as failures. The 1,534 remaining flights reached the ground in each condition. Each median uses only ground crossings. The assisted case recorded a maximum contact spin of 85.85°/s. It missed tilt in 24 flights, sideways speed in eight and distance in one, with overlap. Its median peak horizontal excursion after failure was 6.59 m. The pass score does not account for obstacle clearance. The group rule describes observed results and does not guarantee future reliability.

## Changes to the model

The [original descent](emergency-landing.md) and its five limits apply. The spin check is strictly below 90°/s. The other limits are at most 0.5 m/s downward, 0.5 m/s sideways, 1 m horizontal distance and 10° tilt. Each trial begins near 10 m altitude in simulated wind. At 8 s one rotor loses thrust and reaction torque. Control uses the existing arm detector and spinning recovery. Descent starts after at least 4.5 s of recovery once estimated tilt is within 20°. Score the first 100 Hz sample at or below ground. Tilt over 75° or a 24 s timeout fails the flight.

All conditions use the same original rigid body and no additional aerodynamic yaw drag. The rotor-only variant redistributes a small amount of collective thrust at low altitude with the working motors. The other three variants model a separate external body-axis torque during descent below 0.55 m. A gyro feedback loop targets 76°/s and filters the torque through a 40 ms first-order lag. Its peak command is limited to 1.24 N·m unless otherwise stated. The integrator receives the resulting torque. No angular velocities are overwritten. Median accumulated absolute yaw brake impulse to contact was 0.952 N·m·s.

This additional torque is a substantial assumption. The simulation supplies it without modeling an actuator's mass, energy, reaction forces, mounting or coupling into roll and pitch. The weaker case shows that results depend heavily on that assumption. The model also uses ideal altitude, vertical speed and motor speed readings and omits terrain, ground effect, impact dynamics and landing gear. No hardware was tested.

## Reproduce

Use Python 3.13.9 and the [Linux workflow dependencies](../.github/workflows/spin-braking.yml). Run from the project root.

```sh
python -m pytest -q test_resilience.py test_fault_hover.py test_rotor_out.py test_landing.py test_touchdown_spin.py test_spin_braking.py
python spin_braking.py
python braking_summary.py
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python spin_braking.py --elodin --out results/native-brake
```

NumPy and Elodin share control, motor and sensor code. Both rigid-body backends agreed on all 7,680 verdicts, stop types and event times. Absolute differences in the five touchdown metrics were below 2e-11 in their respective units.

Results are written to results/spin-braking. In trials.csv the approach field excludes spin and passed includes all five targets. Each portfolio example is trial 0 of the first seed, with 10 Hz sample times aligned to the last available sample through contact. The 100 Hz contact values in the CSV take precedence over display rounding.
