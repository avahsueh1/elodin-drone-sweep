# Torque-limited yaw shaping: fresh-seed results

Completed November 29, 2026. **Simple causal slew limiting did not improve the
original rapid-reversal task.** It made the reference easier to track, but
introduced delay and, in the hardest case, a persistent positive reference bias.
No shaped strategy rescued an original failed flight. Original gains and
controller defaults remain unchanged.

## Design and verification

[Predeclared design](yaw-shaping-plan.md), committed before execution at
`49a6cbc`: 64 fresh seed indices (master 20261204), strengths 0.8/1.0/1.2/1.6,
amplitudes ±0.2/0.4/0.8 rad/s, dwell 1/2 seconds, two mixers, three strategies.
This is **9,216 unique 18-second flights**, with shared initial conditions/noise
across comparisons. The actual Elodin 0.21.0 SDK ran through `World.to_jax` on
JAX CPU, 300 Hz control and 900 Hz physics. This is simulation, not hardware.

[Successful Linux run, 21 tests passed](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46309539151).
Tests include unshaped parity in both mixers, raw/shaped scoring independently
recomputed from traces, and acceleration-limit/no-overshoot checks. The downloaded
results also passed the standalone audit of all rows, flags, windows, input/source
hashes, fresh seeds versus all earlier campaigns, limits, and saved example traces.
Reporting and audit helpers were added after the run; measurement provenance
remains the recorded source commit. No selection or retuning followed the results.

The source torque fit and PWM bounds imply nominal steady yaw torque of
0.0826643 Nm and acceleration of 0.4133214 rad/s² (yaw inertia 0.2 kg m²).
The reference moves toward the command by at most acceleration/300 each tick,
scaled by motor strength and either 1.0 or 0.5. Original yaw PID gains remain
P=2.5, I=0.02, D=0.01. Roll/pitch commands and fixed throttle remain identical.
This is an **optimistic steady-state torque-capacity bound**, not a calculation
of instantaneous available torque after motor lag and roll/pitch/lift demands.
Half capacity provides headroom but is not a proof of dynamic feasibility.

## Original task versus the changed reference

Each strategy has 3,072 flights pooled across both mixers. Failure is total
rate-vector RMS >0.25 rad/s after the first second, ground crossing, or tilt
>75°. The main score always uses the original requested command. There were
no ground crossings or tilt failures; every failure below is tracking-related.
Tracking comparisons retain all flights, since every paired flight stayed airborne.

| Strategy | Original-task failures | Additional failures vs unshaped | Failures against its own reference | Mean original yaw RMS | Mean shaped-reference yaw RMS |
|---|---:|---:|---:|---:|---:|
| Unshaped | 2,048 / 3,072 | 0 | 2,048 | 0.5021 | 0.5021 |
| Full torque limit | 2,542 / 3,072 | 494 | 381 | 0.5594 | 0.1798 |
| Half torque limit | 2,706 / 3,072 | 658 | 0 | 0.5316 | 0.1004 |

RMS values are means of per-flight active-window yaw RMS in rad/s; failures use
the full scored window and all three axes. These are different measures.
Every added failure was previously a pass; there were zero fail-to-pass pairs
versus the unshaped strategy. All ±0.4/0.8 cases still failed the original task;
shaping introduced additional failures among the previously passing ±0.2 cases.

Mean normalized original yaw error rose from 1.0562 to 1.2038 (full) and
1.1694 (half). A motionless yaw reference has normalized error 1 on this active
window. Mean in-phase response fell from +0.0382 to −0.1296 and −0.1156:
the delayed motion is negatively correlated with the requested sign on average.
Mean RMS reference deviation from the original request was 0.4884 and 0.4918 rad/s.
Passing the shaped-reference task therefore does not establish that the original
reversals were achieved.

![Prespecified traces](../results/yaw-shaping/reference_traces.png)

The prespecified example uses seed 0, nominal strength, ±0.8 rad/s, one-second
dwell. Starting at zero, the full-limit reference climbs only to +0.4133 during
the positive second, then returns to zero during the negative second. It never
reaches a negative reference; the half-limit trace similarly spans 0 to +0.2067.
The reference cannot catch the alternating request. The plant adds further lag.
This startup/phase bias is a consequence of causal slew limiting on this schedule,
not evidence that the controller can execute a full torque-limited reversal.

## Motor strength and mixer comparison

Original-task failures per **384 flights per mixer/strategy/strength**:

| Strength | Unshaped, old/fixed | Full limit, old/fixed | Half limit, old/fixed |
|---|---:|---:|---:|
| 0.8x | 256 / 256 | 320 / 320 | 320 / 320 |
| 1.0x | 256 / 256 | 319 / 303 | 334 / 323 |
| 1.2x | 256 / 256 | 320 / 320 | 321 / 320 |
| 1.6x | 256 / 256 | 320 / 320 | 384 / 384 |

Increasing strength also increases the allowed reference slope, so this measures
the combined plant-plus-shaper rule. It does not isolate stronger motors with an
identical shaped reference. Stronger motors did not solve the original task;
mean normalized original yaw error increased across strength for both shaped
strategies. The half-limit strategy at 1.6x failed every original-task flight.

At identical gains/strategy/strength/seed, the fixed mixer improved roll/pitch RMS
in **all 1,536 pairs for each strategy**. Mean improvement was 4.07% unshaped,
4.69% full limit, and 3.15% half limit. For the original-task failure criterion,
the fixed mixer prevented 16 failures under full limiting and 12 under half
limiting, with no reverse changes. Those flights already passed without shaping;
this is mitigation of shaping's harm, not a gain over the original baseline.

The metric distinction also matters for the mixer: full-limit failures against
the shaped reference were 179 with the old mixer and 202 with the fixed mixer.
The fix still trades yaw performance for better roll/pitch allocation in some
conditions; it is not universally better under every score.

![Aggregate original-task results](../results/yaw-shaping/heldout_comparison.png)

## Interpretation and reproducibility

A useful follow-up would be a deliberately feasible, zero-centered planned yaw
trajectory with explicit amplitude/dwell tradeoffs, followed by acceleration
feed-forward or lag compensation. Compare against that same feasible trajectory
and retain deviation from the original desired motion as a separate cost. The
current result does not rule out all command shaping; it rejects these two causal
slew limits as improvements to the unchanged rapid-reversal request.

Reproduce from the repository root on Linux using `native/requirements-lock.txt`:

```sh
python -m pytest native/tests native/vendor/drone/test_util.py -q
python native/yaw_shaping.py --out results/yaw-shaping
python native/yaw_shaping_report.py results/yaw-shaping
python native/audit_yaw_shaping.py results/yaw-shaping
```

The manual `yaw-shaping.yml` workflow supports the same sequence. Raw trials,
paired comparisons, source/input hashes, reference comparisons, and six saved
example traces are under [`results/yaw-shaping`](../results/yaw-shaping).
The 64 seeds are reused across conditions, so the pooled flight count does not
represent 9,216 independent disturbances. No significance or hardware claim is
made, and the earlier nominal timestep check does not establish convergence over
this entire grid. All prior experiment outputs are retained unchanged.
