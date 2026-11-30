# Age-aware RPM compensation

Completed November 30, 2026. **All 9,216 selected-controller flights stayed within 9.5-10.5 m**, with observed heights 9.598-10.340 m. Full maneuver passes improved from 8,046 to 9,200. The change rescued 1,154 previously failing matched flights without introducing new failures. Both mixers had identical pass/fail outcomes.

Sixteen cases still failed the unchanged final-second vertical-speed requirement. They are counted as failures despite remaining inside the height band. No controller settings were changed after fresh-seed evaluation.

## What changed

The controller estimates current RPM from the delivered reading, its age and previously issued motor PWM commands. A nominal first-order motor model maintains a prediction history. The difference between an old reading and its same-time model prediction is propagated forward, then blended with the raw reading according to age. The selected transition reaches full projection at **10 ms** (three control ticks); this is not a maximum permitted delay.

Both startup RPM compensation and the existing strength observer consume the current-time estimate. Zero-age readings retain the original behavior, verified on native test trajectories and all immediate-feedback evaluation metrics. Gains, motor-strength observer settings, yaw lead, startup braking and maneuver timing are unchanged. The compensation function receives no true RPM or true strength. Missing-frame handling remains hold-last-value with a timestamp.

## Fresh-seed results

Each strength row pools all six feedback profiles, both starts and turn directions. Each mixer column contains 1,536 flights (64 seed indices x 6 profiles x 2 starts x 2 directions). Height ranges pool both mixers.

| Motor strength | Original mixer full passes | Fixed mixer full passes | Height-band passes, pooled | New height range (m) |
|---|---:|---:|---:|---:|
| 0.8x | 1,532/1,536 | 1,532/1,536 | 3,072/3,072 | 9.678-10.295 |
| 1x | 1,532/1,536 | 1,532/1,536 | 3,072/3,072 | 9.655-10.242 |
| 1.2x | 1,536/1,536 | 1,536/1,536 | 3,072/3,072 | 9.598-10.340 |

Each feedback row below pools all strengths and both mixers (1,536 flights per controller).

| Feedback | Old full passes | New full passes | New height-band passes | New height range (m) |
|---|---:|---:|---:|---:|
| Immediate | 1,536 | 1,536 | 1,536 | 9.601-10.340 |
| 30 ms delay | 1,536 | 1,536 | 1,536 | 9.670-10.333 |
| 100 ms delay | 1,304 | 1,536 | 1,536 | 9.679-10.326 |
| 20% random loss | 1,536 | 1,536 | 1,536 | 9.598-10.340 |
| 200 ms outages | 1,316 | 1,520 | 1,536 | 9.639-10.329 |
| 100 ms delay + outages | 818 | 1,536 | 1,536 | 9.678-10.325 |

The most severe combined-fault condition improved from 818/1,536 full passes and heights 9.186-13.082 m to 1,536/1,536 passes and heights 9.678-10.325 m. The entire startup interval is included. Both controllers passed yaw checks in every evaluated flight; neither had ground crossings.

![Full-flight height ranges by strength and transport](../results/rpm-age/comparison.png)

## Remaining failures

All 16 failures are outage-only cases at seed index 25 (noise seed 4196184569): 0.8x/1.0x strengths, both starts, both turn directions and both mixers. They share one seed index and are not 16 independent observations. Final-second speed peaks were about 0.10010-0.10371 m/s against the 0.10000 m/s limit; their height errors remained below 0.057 m. The requirement was not relaxed.

Across all selected flights, worst final-second height error was 0.08257 m and worst yaw overshoot was 1.5812 degrees. Further work should investigate the residual outage settling on separate development seeds and test motor-model mismatch before broader robustness claims. [Remaining cases](../results/rpm-age/remaining-failures.csv).

## Development and frozen selection

[The predeclared plan](rpm-age-plan.md) used master seed 20261215 with 12 indices and 6,912 executions across four candidates. The ranking penalized newly introduced failures: failed flights + 2 x newly failed matched flights, followed by worst height deviation and declared order.

| Candidate | Failures / 1,728 | Newly failed | Objective | Worst height deviation (m) |
|---|---:|---:|---:|---:|
| baseline | 228 | 0 | 228 | 3.059577 |
| age10 | 0 | 0 | 0 | 0.352625 |
| age30 | 0 | 0 | 0 | 0.353370 |
| age100 | 0 | 0 | 0 | 0.353687 |

The three age-aware candidates all passed development, and their worst-height differences were small. The declared tie-break selected age10; this does not establish that 10 ms is uniquely optimal. Its selection artifact was saved and hashed before evaluation jobs could start. Evaluation used master seed 20261216 with 64 unseen indices and 18,432 executions (old/new paired). All input streams were checked against prior campaigns.

## Reproduction and verification

Enable the frozen controller with `recovery.runner(..., adaptive=True, corrected_torque=True, startup_braking=8.0, rpm_transport="delay100_burst200", rpm_age_policy="age10")`. The default policy remains `baseline` to preserve earlier experiments.

Run `python native/rpm_age_sweep.py --stage evaluation --profile delay100_burst200 --strength 0.8 --selection results/rpm-age/selected.json` in the pinned Linux environment. `python native/rpm_age_report.py` independently audits saved data and rebuilds the summaries and plot.

- [Native workflow 46526105481](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46526105481): all 37 jobs passed at source `82e88efb7c3bbb7edf22f0295e7bf5f089e751e3`. The same 52 distinct tests passed in each of 18 development workers.
- Verified evaluation job start times follow selection completion. Each evaluation worker recorded the exact selection SHA-256.
- Independent audit passed all 108 input/score/trace hashes, complete factorial coverage, matched inputs, source identity, development/evaluation/prior seed separation, selection ranking, acceptance checks, telemetry fault counts and retained extrema.
- Full-rate metrics; retained lowest/highest traces per cell at 30 Hz plus final/extrema samples. The 900 Hz latched minimum is used for low-height scoring. Baseline traces have 37 columns; corrected traces append effective RPM in columns 37:41. All raw rows and selection metadata are saved.

[Summary](../results/rpm-age/summary.json) | [Selection](../results/rpm-age/selected.json) | [Detailed cells](../results/rpm-age/cells.csv) | [Validation](../results/rpm-age/validation.json)

## Limits

These are Elodin 0.21.0/JAX CPU simulations with synthetic stress noise, fixed 30/100 ms delays, random 20% whole-frame loss and recurring 200 ms outages at a fixed phase. True simulated attitude remains available. Initial delay history uses the first acquired sample; this is not a cold-sensor model.

The nominal RPM curve/time constant match the simulator. Strength variation scales thrust and reaction torque, not the RPM response curve or time constant. Robustness to motor-model mismatch, timestamp error, variable delay, reordering, per-motor asynchronous telemetry, wind and hardware remains untested. These results support an application-controller improvement, not a new upstream Elodin bug claim.
