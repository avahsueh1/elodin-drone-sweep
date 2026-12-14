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
