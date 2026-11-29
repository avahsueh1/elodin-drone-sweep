# Native SDK validation and paired mixer experiment

The subsequently completed [mixer follow-up](mixer-followup.md) investigates
the yaw failures and records axis-specific histories and allocation headroom.

Completed November 28, 2026 (America/Los_Angeles).

## Evidence

- [Full Linux run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46221785175), experiment commit `718c531e3ece30df0853b83a83d6f7c6def32db1`.
- Python 3.13.9, Elodin 0.21.0, JAX/JAXlib 0.10.0, NumPy 2.3.4, Ubuntu 24.04 runner. Exact packages are pinned in `native/requirements-lock.txt` and recorded in the result artifact.
- 10 checks passed in 30.67 seconds: six existing drone utility checks and four native integration checks.
- Full campaign completed: 3,136 six-second flights; four batches took 34.308 seconds total including compilation (excluding install, tests, and plotting).
- All 14 vendored drone source/data files matched Git blobs at upstream commit `7776840bfb930104bbc4139759ef13c2d985e718` exactly.
- All 22 recorded source/dependency-file SHA-256 hashes matched the experiment commit.
- Downloaded results were independently checked for 3,136 unique trial keys, 196 cells with 16 trials each, finite numeric fields, consistent failure flags and RMS components, and matching before/after seeds.
- Saved input arrays reproduce SHA-256 `bc9c26d52fc0f4afe60974359d309c9c2d64a1425979f69abac19ebfaee113e7`.
- All three generated figures were inspected.

## What the tests establish

The seed-zero gyro path agrees with the unmodified upstream gyro over 120
control ticks; identical inputs replay deterministically and different gyro
seeds produce different outcomes. Near-freefall is checked with zero motor
strength. A noiseless nominal trajectory is compared at 900/1800 Hz physics
rates over two seconds. This does not prove timestep convergence near every
failure boundary or across the noisy campaign.

This executes the released Python SDK through `World.to_jax` on JAX CPU.
The vendored example revision and released SDK version are separately pinned.
It is not a source-built SDK, native Monte Carlo CLI, Cranelift run, complete
upstream Nix build, or hardware validation.

## Findings and limits

Pitch failures stayed at 265/784 before and after; yaw-stress failures stayed
at 784/784. No paired trial changed pass/fail classification. Before the fix,
pitch had 224 ground crossings and 54 tracking failures (overlapping reasons),
and yaw stress had 224 ground crossings and 784 tracking failures. Neither
profile exceeded the tilt limit before the fix. The nominal pitch cell passed
16/16 trials in both variants; nominal yaw stress failed 16/16 in both.

Mean roll/pitch RMS changes, after minus before, on the 560 pairs per profile
that never crossed ground in either variant:

| Profile | Before mean (rad/s) | After mean (rad/s) | Mean change (rad/s) |
|---|---:|---:|---:|
| Pitch | 0.1596031974 | 0.1594674241 | -0.0001357733 |
| Yaw stress | 0.0922768662 | 0.0906832388 | -0.0015936274 |

Individual tracking changes have both signs. These are descriptive averages
over a selected subgroup. Shared seed indices correlate parameter cells;
treating all pairs as independent observations would overstate precision.
No statistical significance or universal performance gain is claimed.

All yaw-stress flights exceed the total-error threshold, so its binary failure
measure cannot resolve the small continuous tracking changes. The predefined
threshold was not adjusted after seeing this result. A follow-up should log
axis-specific time histories and mixer headroom on representative cases, then
define a separate experiment with fresh seeds before assessing any new maneuver
or threshold. Boundary refinement and noisy timestep checks are also still open.

The mixer algebra regression remains useful independently of this campaign:
[earlier source tests](https://github.com/avahsueh1/elodin/actions/runs/46213639318)
found two failures before the fix and nine passing checks after the fix,
including existing utilities. Flight results do not replace that regression.

## Drone CI contribution

[PR #1016](https://github.com/elodin-sys/elodin/pull/1016) adds
`pytest examples/drone -o 'pythonpath='` to the existing Python example group,
inheriting its `nox-py` dependency and Nix runner. Pipeline syntax and formatting
were checked locally. The actual upstream Buildkite/Nix job was not executed
in this environment; the released-SDK Linux test runs are separate evidence.
