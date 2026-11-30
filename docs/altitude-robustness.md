# Altitude hold with disturbed starts and sensor noise

Completed November 29, 2026. **Noise alone passes this test, but the controller
is not robust to all tested disturbed starts under the full-flight +/-0.5 m
height requirement.** Both mixers give identical pass/fail outcomes. Every
flight completes the yaw task and satisfies the final altitude-settling window;
the failures are earlier dips below 9.5 m.

## Results

Counts pool the two turn directions. Each varied condition has 32 paired seed
indices per sign, so 64 flights per mixer; the deterministic control is run once
per sign. Overall: **388 flights, 194 mixer pairs, 32 tests passed**.

| Condition | Old mixer: complete passes | Fixed mixer: complete passes | Lowest height, either mixer | Highest sampled height, either mixer |
|---|---:|---:|---:|---:|
| Nominal start, no noise | 2 / 2 | 2 / 2 | 9.55354 m | 10.09600 m |
| Nominal start, noisy sensors | 64 / 64 | 64 / 64 | 9.50818 m | 10.11613 m |
| Disturbed start, no noise | 48 / 64 | 48 / 64 | 9.43008 m | 10.12427 m |
| Disturbed start, noisy sensors | 48 / 64 | 48 / 64 | 9.41581 m | 10.12005 m |

All **388 yaw tasks passed**. There were no ground crossings, tilt-limit failures,
yaw-rate-limit failures, or final altitude-window failures. The 64 combined-task
failures are all lower height-band violations. All final heights were within
0.04710 m of 10 m, and all final-second vertical-speed checks passed. Worst final
heading errors were 1.694° outbound and 2.101° on return.

The same eight seed indices (3, 4, 9, 18, 19, 23, 25, 30) fail in both disturbed
conditions, both turn directions and both mixers. Adding noise changes the
continuous trajectories but does not change these pass/fail labels. Likewise,
the mixer fix saves zero and harms zero of the 194 matched pairs. This does not
mean the two mixers are generally equivalent; this workload does not expose a
binary-outcome advantage for either one.

The retained worst disturbed/noisy trace (seed index 23) bottoms out around
0.72 seconds, before the yaw turn starts at 1 second. It is still below 9.5 m
just after the turn begins, then recovers. Its lowest height is 0.58419 m below
the target, exceeding the allowed drop by about 8.4 cm. This diagnostic trace
points to stopped-motor startup recovery as the next problem to address. It was
selected for lowest height after the run and is not an average flight.

Even the noise-only condition has little margin: its worst minimum is only
about 8 mm above the 9.5 m boundary. Zero failures among these chosen seeds is
not evidence of broad reliability.

![All-flight outcomes and minimum heights](../results/altitude-robustness/robustness.png)

## Design and what stayed fixed

The [predeclared design](altitude-robustness-plan.md) was committed before the run.
Altitude/yaw gains, saturation limits, motor strength, 9.37-second planned legs,
five-second settling holds, and 29.74-second mission length are unchanged from
[the nominal altitude-hold milestone](altitude-hold.md). No tuning or relaxed
acceptance was applied after these results.

Disturbed starts use roll/pitch drawn from N(0,3°), clipped to +/-8°, and zero
initial yaw. Body rates are N(0,0.1 rad/s), clipped to +/-0.3; world velocities
are N(0,0.15 m/s), clipped to +/-0.4; height is uniform from 9.9 to 10.1 m.
Motors start stopped in every case. These are chosen bounded test disturbances,
not an operational flight distribution.

Noise-on retains the existing seeded gyro noise, drift and filtering, and adds
height white noise with sigma 0.03 m and vertical-speed white noise with sigma
0.05 m/s at 300 Hz. Fixed per-flight biases have sigma 0.02 m and 0.03 m/s.
Height/velocity randomness uses streams separate from the gyro. The controller
receives those perturbed measurements, while all reported scores use true
simulated state. Attitude feedback and tilt compensation still use true
orientation; this is not an estimator or full sensor-stack evaluation. There is
no wind, motor-strength uncertainty or horizontal position hold.

Master seed 20261205 produces 32 unique noise seeds, verified disjoint from the
previous randomized campaigns. Initial conditions and noise realization are
shared by corresponding old/fixed mixer cases. Seed indices are reused across
signs and conditions, so 388 flights do not mean 388 independent disturbances;
no pooled statistical-significance or hardware-reliability claim is made.

## Acceptance and auditing

Original acceptance is retained: height 9.5–10.5 m including startup; final-second
height error <=0.10 m and |vertical speed|<=0.10 m/s; both destination hold windows
within 5° and |yaw rate|<=0.05 rad/s, with peak tilt<=15°, peak |yaw rate|<=0.8,
and no ground/nonfinite states. Lower height and tilt envelopes use 900 Hz
physics substeps; maximum height and final windows use 300 Hz control samples.

[Successful Linux execution and validation](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46314639594)
at source commit `63ab42e`, using Elodin 0.21.0 and JAX CPU:

- **32 tests passed**, including unchanged quiet-baseline replay, deterministic
  noisy replay, distinct noise streams, and measured noise standard deviations.
- All 388 flights completed with finite data. A successful workflow means the
  experiment executed correctly, not that every flight met mission acceptance.
- Audit passed on Linux and on the downloaded results: input/source/trace hashes,
  fresh seeds, all flags and mixer pairs, plus retained-trace acceptance checks.
- Every flight has a row in `flights.csv`. Full traces are retained for seed zero
  and the lowest-height trial in each sign/condition/mixer cell: 28 traces, with
  selection reasons recorded in metadata. Full histories of the other flights
  are not retained; reproduce them from the recorded inputs and source.

## Reproduce and next experiment

From the repository root in the locked Linux SDK environment:

```sh
python native/altitude_robustness.py --out results/altitude-robustness
```

Or dispatch `altitude-robustness.yml`. Without the SDK, rebuild the audit and
summary figure with:

```sh
python native/altitude_robustness_report.py results/altitude-robustness
```

Next, separate two explicit tasks: recovery from an airborne stopped-motor start,
and an already-hovering drone beginning a turn. A physically consistent hover
initialization may be appropriate for the latter, but must not erase failures
from the stopped-motor task. Any startup-control improvements should be designed
on development seeds and evaluated on new seeds with the same strict startup
window. Mission-specific timestep convergence and an actual estimator remain
unvalidated.
