# Adaptive motor-strength compensation

Completed November 30, 2026. **Adaptation passes 4,506/4,608 fresh-seed flights,
versus 1,536/4,608 with the previous controller.** Both mixers have the same
pass/fail outcomes. All adaptive flights settle near 10 m, but 102 still violate
the full-flight height band. The controller was not retuned after evaluation.

## Results

Each mixer column below includes 768 executions per strength: 64 fresh seed
indices, both turn directions, both starts and all three RPM-feedback levels.
Height ranges pool both mixers. Counts include exact RPM as well as noise.

| Motor strength | Previous passes, each mixer | Adaptive original mixer | Adaptive fixed mixer | Adaptive height range (m) |
|---|---:|---:|---:|---:|
| 0.8x | 0/768 | 734/768 | 734/768 | 9.402-10.463 |
| 1.0x | 768/768 | 768/768 | 768/768 | 9.594-10.357 |
| 1.2x | 0/768 | 751/768 | 751/768 | 9.494-11.282 |

Restricting to **noisy RPM only**, adaptive passes are **488/512, 512/512 and
500/512 per mixer** at 0.8x, 1x and 1.2x respectively. That is 3,000/3,072
executions across both mixers. Detailed noise/start breakdowns are in
[cells.csv](../results/strength-compensation/cells.csv).

All 4,608 adaptive flights meet final-second height and vertical-speed limits.
Worst final-second height error is 9.153 cm and worst vertical speed is
0.0719 m/s. All 9,216 yaw missions pass, with no ground crossings. Across 4,608
matched controller pairs, adaptation saves 2,970 cases and harms zero; across
4,608 mixer pairs, no pass/fail outcome changes. Trajectories are not identical.

At **0.8x**, the remaining 68 failed executions are stopped-motor starts that
dip below 9.5 m. All hover-start cases pass. These failures span six seed
indices, not 68 independent disturbances. The worst retained trajectory reaches
about 9.402 m at 0.94 seconds, before the turn starts, then finishes 8.25 mm
from the target. Its initial vertical speed is -0.4 m/s. The persistent offset
is removed, while startup recovery still has inadequate margin for some starts.

At **1.2x**, 34 executions fail the height band: 32 exceed 10.5 m and two fall
below 9.5 m, spanning three seed indices. The largest excursion reaches
11.282 m. These failures occur in both stopped and hover-start conditions;
all still satisfy final settling and yaw requirements. The maximum-height case
was not retained as a full trajectory because the predeclared diagnostic rule
kept minimum-height cases. Its score is retained, but its transient mechanism
needs a focused replay before attributing a cause.

At **nominal strength**, both controllers pass every case. Adaptation increases
the overall height range from 9.648-10.282 m to 9.594-10.357 m. It therefore
adds transient variation even though it introduces no acceptance failures.

![Stress RPM height comparison](../results/strength-compensation/comparison.png)

The next useful change is to improve transient recovery using development-only
diagnostics, then test again on new seeds. The current result supports improved
strength compensation, not a guarantee of staying within 10 +/-0.5 m.

## Controller change

The previous altitude controller used a nominal thrust model even when actual
motor strength changed. Its limited integral correction could not remove the
resulting height offsets. The new application controller estimates effective
strength from a quarter-second window of vertical motion and measured RPM.
It uses that estimate when converting requested lift into rotor speed and
throttle. It does not read the trial's true strength multiplier.

For each window, the estimate compares measured velocity change plus gravity
against nominal lift integrated from RPM and attitude. Fixed velocity-sensor
bias cancels in the difference. Estimates are bounded to 0.6-1.4 and blended
with the previous estimate. Insufficient-lift windows are skipped. RPM bias,
unmodeled drag and sampling error can affect the estimate; it is an effective
control correction, not an identified physical motor parameter.

Altitude gains, integral limits, startup gain 4, yaw lead 1.2 seconds and the
planned turn timing remain unchanged. The feature is opt-in through
`recovery.runner(..., adaptive=True)`, preserving older experiments.

## Evaluation design

The [predeclared plan](strength-compensation-plan.md) uses 8 development seed
indices and then 64 fresh indices. Both controllers run with strengths
0.8/1/1.2, exact/moderate/stress RPM measurements, stopped/hover motor starts,
both signed 90-degree turn-and-return missions and both mixers. There are
1,152 development executions and 9,216 evaluation executions. Paired cases
share inputs and noise draws; executions are not independent observations.

Development passed without parameter changes: adaptation saved 384 previously
failed cases and introduced zero failures. All 576 adaptive development flights
passed. Only then did the workflow start evaluation with the same source commit.

Acceptance remains the full-flight 9.5-10.5 m height band, final-second height
error at most 0.1 m and vertical speed at most 0.1 m/s, plus the existing yaw,
tilt, yaw-rate, ground-contact and finite-state checks. Scores use full-resolution
simulation samples. Stored diagnostic trajectories are downsampled to 30 Hz
plus the final sample, selecting the lowest-height trial per condition after
execution; they are not a random sample.

RPM noise uses the previous campaign's synthetic per-rotor white noise and
fixed bias, with independent streams from altitude and gyro noise. These are
not measured hardware noise specifications. Both controllers still receive
true simulated attitude. There is no telemetry latency, dropout, wind campaign,
per-motor strength imbalance or hardware validation. Hover initialization uses
the actual strength to establish the initial rotor state; both controllers
start with a nominal model and the adaptive estimate starts at 1.

## Reproduction

Use the `strength-compensation.yml` workflow and the locked Linux Elodin 0.21.0,
JAX CPU environment. Download its six named artifacts into
`results/strength-compensation/{development,evaluation}/strength-{0.8,1,1.2}`.
Run `python native/strength_compensation_report.py results/strength-compensation`
to audit source/data hashes, seed separation, complete paired coverage,
acceptance, estimator bounds and retained trajectories, and regenerate the plot.
Per-flight scores, observer diagnostics and provenance are saved with each batch.

[Verified workflow](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46484450030),
source commit `2876263e9b5c5c31edf613b965df4486302cd4bb`: **44 distinct tests pass**
in each of the six Linux jobs. The independent local saved-data audit also passes.
See [validation](../results/strength-compensation/validation.json) and
[summary](../results/strength-compensation/summary.json).
