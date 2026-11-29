# Original NumPy fallback study

A small simulation study inspired by a suggestion to explore Elodin's drone
and Monte Carlo examples: vary controller tuning and motor strength, then plot
where a fixed maneuver fails.

**Historical standalone NumPy study. This implementation does not run the SDK.** See the [current SDK experiment](../README.md) for the subsequently completed native Python SDK campaign.
Native SDK installation failed on this Windows host because no matching wheel
was available. [Exact environment and install evidence](environment.md).
This is simulation work, with no hardware validation or claim of SDK parity.

## Run

Use Python **3.13.9**. From the repository root:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python sweep.py
```

The last command runs all 5,408 flights (13 x 13 x 32), writes CSVs and metadata,
and generates both PNGs in `results/full`. `python sweep.py --quick` runs
200 flights in `results/quick`. `--seed INTEGER` and `--out PATH` are available.
Use a separate output path for experiments to preserve the checked-in results.
Run checks with `python -m unittest discover -s tests -v`.

## Model and experiment

Sources are pinned to [Elodin commit d76a373](https://github.com/elodin-sys/elodin/tree/d76a3731086ff5cdf1d5b1aeb518f66177bb63e3).
The [native Monte Carlo example](https://github.com/elodin-sys/elodin/tree/d76a3731086ff5cdf1d5b1aeb518f66177bb63e3/examples/monte-carlo)
informed the parameter/trial/result workflow. The actual simulation is a NumPy
adaptation of the [drone example](https://github.com/elodin-sys/elodin/tree/d76a3731086ff5cdf1d5b1aeb518f66177bb63e3/examples/drone),
using its EDU-450 configuration (1 kg, inertia [0.1, 0.1, 0.2] kg m², 0.24 m arms).
Reference code, measured motor curve and Apache license are in `vendor/elodin`.

The model retains the rate PID with error/derivative filters, Quad-X allocation,
inverse thrust polynomial, measured PWM-to-RPM interpolation, 0.1 s motor lag,
RPM-squared thrust/reaction torque, gravity and quadratic drag. Body angular
motion includes the gyroscopic cross term. Translation uses semi-implicit Euler;
orientation uses a normalized first-order quaternion update. Control runs at
300 Hz, with three physics substeps (900 Hz). The upstream numeric truthiness
condition in yaw allocation is retained verbatim in meaning.

The six-second maneuver is the first six pitch-rate targets from upstream's
rate flight plan: [0, 0.3, -0.2, 0, 0.4, -0.7] rad/s, one second each. Roll and
yaw targets are zero. Throttle stays at the upstream EDU-450 value of 0.40.
There is no altitude or position controller. Start height is deliberately
10 m to leave recovery room; upstream starts at 2 m.

| Parameter | Values | Meaning |
|---|---|---|
| PID multiplier | 0.1 to 4.0, 13 values | Scales all rate P/I/D gains together |
| Motor strength | 0.4 to 1.6, 13 values | Scales thrust and reaction torque together; controller is unaware |

Each cell has 32 trials. Initial body rates are independent N(0, 0.15²) rad/s;
small rotation-vector components N(0, (3°)²); linear velocities N(0, 0.1²) m/s;
height N(10, 0.2²) m. Gyro measurements add a fixed per-trial, per-axis
N(0, 0.005²) rad/s bias and independent N(0, 0.01²) rad/s noise at each control
tick. These are local simplified noise assumptions, not an upstream sensor port.
Seed 20261109 is fixed; each trial index reuses the same random draws across
grid cells to make comparisons less noisy. Trials within a cell are independent.

## Failure criteria

A trial fails if any of the following occurs:

- RMS Euclidean body-rate tracking error exceeds **0.25 rad/s**, over t >= 1 s.
- Body thrust-axis tilt from world up exceeds **75°** at any physics substep.
- Height reaches **0 m** at any physics substep.
- A nonfinite state appears. The campaign refuses to publish plots if this happens.

These are exploratory engineering thresholds, not certified safety limits.
The RMS threshold is substantial relative to the 0.2–0.7 rad/s commands; tilt
and ground crossing mark loss of the flight envelope. Ground is an absorbing
failure flag, not a contact model: simulation continues mathematically after
crossing it, so later metrics on those flights are not physical post-impact data.
Failure reasons may overlap.

## Results

The full run recorded **2,097 failures out of 5,408 trials** across the chosen
grid (this aggregate is not a real-world failure probability). The nominal
1x gain / 1x strength cell had **0/32 failures**. At nominal gains, reducing
motor strength to 0.7x produced **25/32 failures**, while 0.8x produced **0/32**.
At nominal motor strength, 0.2x gains failed **32/32**, 0.3x failed **3/32**,
and sampled gains from 0.5x through 4x had **0/32**. This grid found weak-control
and weak-lift boundaries, not a high-gain instability boundary.

Across the grid, ground crossing was flagged in 1,614 flights and tracking
error in 931; these overlap. No tilt-limit or nonfinite failures occurred.
The recorded full sweep took about 30 seconds on the development host.

![Failure map](../results/full/failure_heatmap.png)
![One-dimensional slices](../results/full/gain_slices.png)

The cyan line interpolates the empirical 50% failure level between sampled
cells. It is not a confidence boundary or an exact physical stability limit.
Slice shading is a pointwise 95% Wilson binomial interval. With 32 trials,
zero observed failures still permits a failure probability of about 10.7%
at the upper end of that interval. Correlation between cells from shared
randomness means these are not simultaneous intervals for the entire map.

`results/full/trials.csv` contains every trial and reason flag; `grid.csv`
contains rates and intervals; `metadata.json` records settings, seed, versions,
source hashes, runtime, and summary counts.

## Limits and next steps

This is a rate-control experiment, not position tracking. Weak motors can fail
because fixed throttle cannot support weight; that is distinct from controller
instability. Gain and motor-strength effects also depend on this short maneuver,
chosen noise model, starting height, thresholds, and fixed mass/inertia.

There is no MEKF, accelerometer/magnetometer model, upstream gyro filtering,
battery depletion, wind, ground contact or hardware data. The outer attitude
controller is bypassed intentionally, following upstream's rate-only mode.
The NumPy implementation has not been numerically compared with Elodin.

Next: run the native SDK on a supported host and compare trajectories; refine
the grid and add trials near the boundary; vary the failure thresholds and
duration; then study attitude control and estimation separately. Tests cover
motor bounds/symmetry, a known quaternion rotation, repeatability, timestep
sensitivity at nominal conditions, and binomial interval behavior.

