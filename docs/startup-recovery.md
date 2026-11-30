# Weak-motor startup recovery

Completed November 30, 2026. **The selected controller passes all 3,072 fresh
evaluation flights**, versus 3,028/3,072 with the previous controller. All 44
previous failures are rescued and no new failures occur. Both mixers have the
same pass/fail outcomes, with no ground crossings.

The change adds lift in response to measured downward velocity during startup,
retains the existing +/-4 m/s^2 acceleration-demand limit, and fades out between
1 and 1.5 seconds. It uses corrected torque physics and the existing adaptive
motor-strength estimate. It does not read true motor strength. The entire
startup interval is still included in the 9.5-10.5 m requirement.

## Fresh-seed results

Each mixer column contains 512 flights per strength: 64 seed indices, both
turn directions, both starts and moderate/stress RPM noise. Height ranges
pool both mixers. All selected-controller flights also pass yaw and settling
requirements; worst final-second height error is 0.0884 m and worst vertical
speed is 0.0736 m/s. Worst yaw overshoot is 1.408 degrees.

| Strength | Previous passes, pooled | New original mixer | New fixed mixer | New full-flight height range (m) |
|---|---:|---:|---:|---:|
| 0.8x | 980/1,024 | 512/512 | 512/512 | 9.648-10.319 |
| 1.0x | 1,024/1,024 | 512/512 | 512/512 | 9.717-10.275 |
| 1.2x | 1,024/1,024 | 512/512 | 512/512 | 9.674-10.446 |

Weak-motor minimum height improves from 9.456 to 9.648 m. The smallest overall
upper-band margin is about 5.4 cm at 1.2x strength, so passing this study is not
a guarantee outside these tested conditions. Some individual trajectory metrics
are slightly worse: for example, the 1.2x minimum moves from 9.679 to 9.674 m.
The no-regression result concerns complete pass/fail outcomes, not every metric.

![Startup minimum-height comparison](../results/startup-recovery/comparison.png)

## Development and selection

The [predeclared plan](startup-recovery-plan.md) tested gains 0, 2, 4 and 8 /s
on development master seed 20261212, with 12 indices and the same strength,
noise, start, sign and mixer conditions. There were 2,304 development executions.
Every eligible candidate had to preserve all previously passing cases.

| Gain | Development failures / 576 | Newly failed cases | Worst height deviation (m) |
|---|---:|---:|---:|
| 0 | 16 | 0 | 0.6014 |
| 2 | 0 | 0 | 0.4649 |
| 4 | 0 | 0 | 0.4180 |
| 8 | 0 | 0 | 0.3946 |

Gain **8 /s** won the declared failures/height-deviation/gain ranking. The
workflow saved and hashed its selection before allowing evaluation on master
seed 20261213, with 64 unseen indices. Evaluation contains 6,144 executions
across baseline and selected settings. No settings changed afterward. All seed
streams are disjoint from prior saved inputs; executions sharing indices are
paired, not independent statistical samples.

## Use and verification

Enable the selected controller with
`recovery.runner(..., adaptive=True, corrected_torque=True, startup_braking=8.0)`.
The default braking gain remains zero so older experiments retain their
original behavior. Other gains, observer settings, RPM compensation and
maneuver timing are unchanged. This is an application controller improvement,
not a new upstream PR.

[Run 46503183491](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46503183491)
completed successfully at source `d83f7b0ed2b908d26a1771a5e2754de3ef1983f4`.
The same **45 distinct tests** passed in each of the three development workers.
The independent local report audited hashes, full condition coverage,
selection ranking, evaluation selection hashes, seed separation, acceptance,
finite values and retained height extrema. Lowest and highest cases per cell
are retained at 30 Hz plus extrema/final samples; scores use full-rate data.

Run `python native/startup_recovery_report.py` to regenerate the audit, summary
and plot. See [selection](../results/startup-recovery/selected.json),
[summary](../results/startup-recovery/summary.json), and
[validation](../results/startup-recovery/validation.json).

These are Elodin 0.21.0/JAX CPU simulations with synthetic sensor noise and
true simulated attitude. Wind, RPM delay/dropouts, motor imbalance and hardware
remain untested. The maneuver is the existing 90-degree turn and return at a
10 m target, not a waypoint-navigation or physical-flight validation.
