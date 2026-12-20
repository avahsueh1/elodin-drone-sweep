# Complete loss of one rotor

[Elodin validation and scores](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/50577590687) · [Controller](../rotor_out.py) · [Tests](../test_rotor_out.py)

The quadcopter can return to position while spinning in this 24-second simulation. Heading control is sacrificed. This experiment does not establish a steady hover, a safe landing or hardware performance.

## Matched trials

A 1 kg simulated quadcopter starts near a 10 m hover. At 8 seconds one rotor permanently loses all modeled thrust and reaction torque. The simulation repeats each of 256 initial states and noise sequences for all four rotor positions and five strategies. Development used seed 47. Evaluation used seed 271828.

| Strategy | Passed / 1,024 | Early stops |
|---|---:|---:|
| Previous efficiency compensation | 0 | 1,024 |
| Spinning recovery, original motor limits | 1,009 | 2 |
| Same with 50 ms extra delay | 504 | 302 |
| Alternate tuning, zero minimum opposite RPM | 507 | 0 |
| Same alternate tuning, faster opposite braking | 888 | 0 |

The primary recovery passed 256, 245, 256 and 252 trials for rotors 1 through 4. The last two rows use their own common tuning and isolate the change from a 100 ms to 10 ms opposite motor deceleration time constant. They are sensitivity checks. The primary result uses the original 100 ms lag and original minimum RPM on all working motors.

The 100 Hz score requires altitude within 0.5 m throughout, no ground contact or tilt above 75 degrees, and horizontal distance within 0.75 m for all of the last five seconds. Among primary passes, median peak distance was 6.605 m and median peak tilt was 48.9 degrees. None stayed within 1 m of the target throughout the event. Median absolute body-axis spin grew from 311 degrees per second at 19 s to 442 at 24 s. There is no heading, spin or velocity requirement. Early termination truncates the peak metrics.

## Controller and limitations

The previous gyro and RPM monitor detects the affected arm. The new mode assumes that an alarm means total loss. It is evaluated only on single permanent failures. The failed rotor produces zero force even if the simulated drive still reports RPM. A jam, stopped shaft with zero RPM telemetry or broken sensor requires a separate model and detector.

The surviving pair controls one tilt axis through differential thrust. The opposite motor controls the perpendicular axis in one direction. The controller allows rotation around the vertical body axis, shifts its initial tilt target during spin-up and briefly boosts total thrust. Two finite-horizon quadratic feedback gain schedules blend from tilt stabilization to position recovery as measured spin increases. The simulation clips commanded motor speeds and integrates nonlinear rigid-body dynamics.

The model uses fixed wind and gust profiles, GPS, ideal vertical sensing, known inertia and exact RPM. It omits rotational aerodynamic drag, ground effects, obstacle collisions and battery limits. Spin continues to accelerate. Follow-up experiments should measure whether rotation stays bounded over longer periods and whether a descent can meet limits on vertical speed, lateral speed, tilt and yaw rate before contact.

## Reproduce

Use Python 3.13.9, NumPy 2.3.4 and the pinned SDK environment in the [Linux workflow](../.github/workflows/rotor-out.yml). From the repository root run

```sh
python -m pytest -q test_resilience.py test_fault_hover.py test_rotor_out.py
python rotor_out.py
python rotor_report.py
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true python rotor_out.py --elodin --out results/rotor-native
```

Open results/rotor-out/index.html. The example tracks come from NumPy. NumPy and Elodin share the controller, sensors and motor model. The two rigid-body backends agreed on all 5,120 verdicts, stop times, alarm times and identified arms. Maximum difference in peak horizontal distance was below 5e-10 m.

The tracks archive uses time, flight and channel axes. Poses include position, wxyz quaternion and estimated XY. History contains body angular velocity, world velocity and four actual thrusts. Samples run from 0.1 to 24 s at 10 Hz. Ignore padded values after the stop. The replay ends on the first sampled frozen pose for stopped trials.
