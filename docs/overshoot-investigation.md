# Overshoot investigation: physical reaction torque was halved

Investigated November 30, 2026. A bug in the original drone example's physics
halves each motor's fitted reaction torque. Correcting it reduces the worst
targeted adaptive-controller replay from **11.282 m to 10.265 m**, without
changing gains, input seeds, mixer choice, RPM noise or maneuver timing.
This is a targeted diagnosis, not a new random-seed robustness campaign.

Opened upstream [PR #1019](https://github.com/elodin-sys/elodin/pull/1019), targeting
Elodin's `main`. It contains only `sim.py` and the new regression test; it is not
merged. Head: `a2327fce67d24e855a777ebf018ee0ed7d89ce71`.

## Upstream defect

The original `examples/drone/sim.py` fits a torque coefficient against the
CSV's **Torque (N*m)** column. It then computes
`rpm**2 * torque_constant * yaw_factor`. `Frame.QUAD_X.motor_matrix` normalizes
the yaw allocation row to `[-0.5, -0.5, 0.5, 0.5]`. Reusing those allocation
weights in the physics halves the calibrated torque magnitude.

The fitted model predicts 0.03927694 N*m at 20,000 RPM; the original dynamics
produces 0.01963847 N*m. The fix uses `jnp.sign(yaw_factor)` so direction is
preserved without changing the fitted magnitude. This is independent of the
yaw-headroom selection bug in PR #1014: that changes allocation in `motors.py`,
while this changes physical motor torque in `sim.py`.

The pinned `motors.py`, `sim.py`, `control.py`, `filter.py` and thrust-curve CSV
were checked against upstream main `f2c307d02f982cd6cd6ec8b15bca7ff6b6694827`
and match after line-ending normalization. The regression also runs on the
actual upstream patch checkout, without importing our planner or altitude code.

Two regression cases exercise original `motor_thrust_response` through the real
Elodin SDK: initially stopped rotors and already-spinning rotors. Both fail the
torque assertion on original code and pass after the one-line correction. They
also verify unchanged RPM lag and thrust against the fitted model. The regression
uses distinct motor PWMs and checks both reaction-torque signs.

## Why this contributed to the altitude overshoot

The worst case starts with -0.3 rad/s yaw rate. The rate controller asks for a
large positive yaw correction. With understated physical yaw authority, this
demand persists. The mixer can increase collective lift to preserve attitude
authority, so the altitude controller cannot always get the low lift it requests.
At 0.5 seconds in the original-model replay, requested lift is about 2.09 N but
actual motor lift is about 9.91 N. The height peaks at 11.282 m near 2.47 seconds.

The corrected torque model removes that particular prolonged conflict: the
same case peaks at 10.265 m. This does not establish that collective boosting
itself is a bug; the issue isolated here is the physical torque magnitude.
See the [original upstream calculation](https://github.com/elodin-sys/elodin/blob/f2c307d02f982cd6cd6ec8b15bca7ff6b6694827/examples/drone/sim.py)
and [allocation weights](https://github.com/elodin-sys/elodin/blob/f2c307d02f982cd6cd6ec8b15bca7ff6b6694827/examples/drone/config.py).

![Same-case height and lift comparison](../results/overshoot-probe/comparison.png)

## Targeted replay results

All 32 original replays reproduce the saved campaign scores within 1e-10
absolute/relative tolerance. The corrected run changes only the physical torque
line in the vendored source. Both controllers and mixers, exact/stress RPM,
the positive turn direction, strong hover starts (indices 26, 55, 63), and one
weak stopped start (index 13) are included. These are selected prior cases,
not fresh random samples and not every failure from the previous campaign.

| Controller and strength | Original model passes | Corrected model passes |
|---|---:|---:|
| Adaptive, 1.2x | 4/12 | 12/12 |
| Adaptive, 0.8x | 0/4 | 0/4 |
| Previous nominal-model controller, 1.2x | 0/12 | 0/12 |
| Previous nominal-model controller, 0.8x | 0/4 | 0/4 |

The previous controller still has a steady height offset under unknown motor
strength. The weak stopped-start dip remains: one representative fixed-mixer
stress case changes from 9.4097 to 9.4100 m. This physics correction is therefore
not a complete solution for startup recovery, and does not justify re-labeling
any older campaign as passing.

## Verification and artifacts

- Original score reproduction: [run 46489814667](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46489814667).
- Failing-before/passing-after regression and corrected replays: the successful
  `sdk` job in [run 46490748176](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46490748176).
- Exact upstream patch checks on Elodin 0.21.0 and 0.21.1:
  [run 46491894543](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46491894543).
  Eight tests pass on each version (two new cases plus six existing utility
  tests), with both changed files passing Ruff format and lint checks.
- The Nix job in the second run failed while preparing the upstream dev shell:
  the GitHub runner ran out of disk space. It did not reach `just install py`;
  a full source-build result is not claimed.
- `native/overshoot_report.py` audits full-trace hashes, scores and finite data,
  then saves 30 Hz diagnostic samples plus extrema/final samples. The compact
  traces and their hashes are committed. Original 300 Hz files remain in the
  workflow artifacts and local ignored `traces.npz` files (about 81 MB each).
- [Paired comparison](../results/overshoot-probe/comparison.json) retains every
  before/after score. No new failures occur among these 32 matched pairs.

The workflow links refer to this private project. The upstream PR's regression
test is self-contained in the public fork, so maintainers need not access these
private artifacts to verify the torque defect.
