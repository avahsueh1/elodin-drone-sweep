# Fresh-seed validation with corrected torque physics

Completed November 30, 2026. The planner can now select the PR #1019 physical
torque correction with `recovery.runner(..., corrected_torque=True)`. Its
original default is retained for reproducibility. Hover initialization uses
the same selected physical torque convention.

The frozen adaptive controller completed 9,216 executions comparing both
physics models, both mixers, strengths 0.8/1/1.2, three RPM-noise levels,
both start conditions and both signed turn-and-return missions. There are 64
fresh paired seed indices (master 20261211), checked against prior saved inputs.
No gains, estimator settings, maneuver timing or acceptance thresholds changed.
These executions share inputs and are not independent statistical observations.

| Strength | Original physics passes | Corrected physics passes | Corrected height range (m) |
|---|---:|---:|---:|
| 0.8x | 1,448/1,536 | 1,440/1,536 | 9.368-10.316 |
| 1.0x | 1,536/1,536 | 1,536/1,536 | 9.622-10.241 |
| 1.2x | 1,518/1,536 | 1,536/1,536 | 9.651-10.357 |

Both mixers have identical pass/fail outcomes in all matched cases. The physics
correction saves 18 strong-motor cases and introduces eight weak-motor failures:
overall 4,512/4,608 passes versus 4,502/4,608. No ground crossings occur. In the
strong-motor group, worst upper height falls from 11.174 m to 10.357 m.

All 96 corrected-model failures are weak-motor stopped starts. They span 11
seed indices and pass yaw tracking and final settling. Each mixer passes
336/384 stopped-start executions and all 384/384 hover starts at 0.8x. The eight
new failures cross the 9.5 m boundary by about 0.6-2.7 mm; they are retained as
failures. The overall worst weak-motor height remains 9.368 m near 0.94 seconds.

![Stress RPM pass comparison](../results/torque-validation/comparison.png)

## Next controller milestone

Improve weak-motor startup recovery under corrected physics. Investigate how
quickly the initial strength estimate and RPM spin-up compensation respond to
downward motion, using new development seeds. Keep the full startup interval
in the 9.5-10.5 m requirement, preserve final height/speed and yaw limits, and
freeze any selected change before another unseen evaluation set. Do not tune
against this evaluation and then reuse it as a fresh test.

The next change should address this measured startup problem before adding
waypoint navigation or more aggressive maneuver timing. The torque correction
does not justify claiming that every flight stays within the height band.

## Verification

[Run 46496429413](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46496429413)
completed successfully. The same 44-test suite passed in each of three Linux
jobs. The local independent audit verified file hashes, complete factorial
coverage, paired inputs, seed separation, acceptance flags, finite values and
retained trajectory extrema. Source commit and artifact hashes are recorded
per strength. These are Elodin 0.21.0/JAX CPU simulations, not hardware results;
true attitude and synthetic sensor noise remain model assumptions.

Run `python native/torque_validation_report.py` to regenerate the audit, summary
and plot. Diagnostic retention now includes each cell's highest- and
lowest-height trials at 30 Hz plus extrema/final samples; scores use full-rate
data. Both upstream PRs were open when this milestone began; this work does
not merge either PR.
