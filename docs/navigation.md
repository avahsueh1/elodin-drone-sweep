# Horizontal control in the NumPy simulator

The study uses the fallback model at 169622c. For each of 32 initial conditions
we ran six 40-second simulations. We used seed 17 with eight trials during
development, then fixed the arrival rule before evaluating seed 1211.
All 192 evaluation trajectories reproduced exactly on a second local run.

![Distance and route traces](../results/navigation/navigation.png)

| Scenario | Passes / 32 | Median final-window maximum radius (m) |
|---|---:|---:|
| No horizontal feedback | 1 | 7.293 |
| Position hold | 32 | <0.001 |
| Wind without horizontal feedback | 0 | 59.215 |
| Wind with position hold | 32 | 0.100 |
| Wind and noisy GPS | 32 | 0.240 |
| Square route with wind and noisy GPS | 32 | 0.242 |

A pass requires height within 0.5 m of 10 m throughout and horizontal distance
within 0.75 m of the origin at all 10 Hz samples in the last five seconds.
For the route, all four arrivals must also be within 0.65 m of the true target
when declared. The worst altitude error across these runs was 0.072 m rounded.
The last-window metric does not measure cross-track error during travel.

The route visits (3,0), (3,3), (0,3), then (0,0) in meters. Advancement uses
estimated distance below 0.30 m and estimated speed below 0.35 m/s for 0.8 s.
One early development arrival missed the true tolerance with the original
0.45 m, 0.6 s rule. Truth is used for scoring independently of advancement.

The 100 Hz model reuses the motor curve, inertia, arm geometry, rotation and
quaternion integration from model.py. It starts at hover RPM, maps collective
and moments directly to rotor demands, uses full signed reaction torque and
includes rotor lag. This bypasses the original PWM mixer. The no-hold controls
retain vertical and leveling feedback. Wind starts at 3 s with a sinusoidal
component and a lateral gust from 12 to 15 s, acting via relative-air drag.
The GPS proxy provides 5 Hz horizontal fixes with independent Gaussian noise
(0.18 m position, 0.08 m/s velocity) and fixed per-trial bias (0.08 m standard
deviation). Between fixes the filtered velocity propagates position.

Attitude, body rates and vertical state are exact. The wind pattern is shared,
motor strength is nominal, and the model excludes GPS outages and latency.
These results do not establish performance on hardware or reproduce the
estimated-attitude drift study from the outer README. Native validation
requires the corresponding controller revision and a supported SDK host.

## Reproduce from the sweep checkout

    python navigation.py --seed 1211 --count 32
    python plot_navigation.py
    python -m unittest discover -s tests -v

[Trial scores](../results/navigation/trials.csv) and
[positions](../results/navigation/positions.npz) use scenario-major trial order.
The xyz array has axes time, flight, coordinate and starts at 0.1 s.

## Elodin comparison and replay

[Linux comparison run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/49226415682)
used Python 3.13.9, the native lockfile (Elodin 0.21.0) and CPU JAX with 64-bit
precision. Elodin six_dof advanced the rigid body at 100 Hz. Both backends
shared the NumPy controller, force model, estimated horizontal position and
disturbances. The largest sampled position difference was 5.03e-14 m.
This checks the integration interface under matched inputs. It does not
independently validate the controller, sensors or force model.

All four controlled groups passed 32/32. The uncontrolled groups passed
1/32 in calm air and 0/32 in wind. Trials are paired across groups.

From this checkout on a supported Linux host with the native dependencies,
run the following commands with JAX_ENABLE_X64=true and JAX_PLATFORMS=cpu.

    python navigation.py --elodin
    python dashboard.py

Open results/navigation-elodin/index.html locally. The viewer embeds all
192 tracks. Keep the CSV and NPZ next to it for the raw data links.
Trial numbers are zero-based. Playback positions are rounded to 0.1 mm
after scoring. The viewer supports scrubbing, speed control, and comparing
the same trial across all six scenarios.
