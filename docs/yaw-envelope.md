# Yaw amplitude, dwell time, and motor strength

This experiment extends the [mixer diagnosis](mixer-followup.md) with a fixed
18-second flight duration. The [design](yaw-envelope-plan.md) was committed
before execution. The original campaigns remain unchanged.

## Results

The [full Linux run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46303721072)
completed all **2,560 flights**, with **13 checks passing** in 25.99 seconds.
The measurements were generated at commit `bc49b07`. All reported differences
below are descriptive results for this fixed controller and sampled grid.

| Motor strength | Failures before | Failures after | Ground crossings per variant |
|---|---:|---:|---:|
| 0.65x | 256/256 | 256/256 | 256/256 |
| 0.8x | 125/256 | 126/256 | 0/256 |
| 1.0x | 112/256 | 112/256 | 0/256 |
| 1.2x | 112/256 | 112/256 | 0/256 |
| 1.6x | 112/256 | 112/256 | 0/256 |

No trial exceeded the tilt limit. At 0.65x, every trial crossed ground;
changing yaw amplitude or dwell did not overcome that fixed-throttle lift
limitation. At all other strengths, failures were tracking failures rather
than ground crossings. These grid totals are not real-world failure probabilities.

For both mixer versions, every tested 0.1 and 0.2 rad/s cell at strength 0.8x
or higher passed all 16 trials. At 0.4 rad/s, an eight-second dwell passed
16/16 at nominal or stronger motors; shorter dwells failed 16/16. The 0.8x,
0.4 rad/s, eight-second cell was borderline: 13 failures before and 14 after.
At 0.8 rad/s, all tested cells failed the full-window criterion, even though
the long-dwell flights often settled well near the end of a segment.

### What longer dwell and stronger motors change

For the corrected mixer at yaw amplitude 0.8 rad/s:

| Motor strength | Active yaw RMS, 1 s dwell | Active yaw RMS, 8 s dwell | Tail yaw RMS, 8 s dwell |
|---|---:|---:|---:|
| 0.8x | 0.83772 | 0.62843 | 0.03312 |
| 1.0x | 0.84783 | 0.56441 | 0.01320 |
| 1.6x | 0.88406 | 0.45309 | 0.01289 |

Values are mean per-flight RMS in rad/s over 16 trials. Longer holds give
the controller time to settle; their low tail errors coexist with large
errors during acceleration and reversal. A full-window failure therefore
does not necessarily mean the vehicle never reaches the commanded rate.

Stronger motors reduce active-window error at long dwell, but not uniformly
at rapid reversals: the one-second values above get slightly worse as strength
increases, even while segment-tail error improves. The controller gains were
not retuned for strength. The torque bound alone cannot predict this tracking
metric, and this experiment does not isolate the detailed feedback mechanism.

Passing also need not mean close tracking relative to command size. At nominal
strength, 0.2 rad/s amplitude, and one-second dwell, corrected-mixer yaw RMS
is 0.21635 rad/s, or **1.08 times the amplitude**, despite all trials passing
the absolute total-error criterion. At eight-second dwell it falls to 0.08493
rad/s, with tail RMS 0.00384 rad/s.

![Effect of motor strength and dwell](../results/yaw-envelope/dwell_response.png)

### What the mixer fix changes

All **64 cells with airborne pairs** had lower mean active roll/pitch RMS
after the fix. Mean improvements ranged from 0.000146 to 0.008743 rad/s;
this does not imply every individual flight improved. At nominal strength,
0.8 rad/s amplitude, and one-second dwell, mean roll/pitch RMS fell from
0.10206 to 0.09823 rad/s. The fraction of active ticks with common RPY
allocation scaling fell from 96.67% to 1.26%.

There were **zero fail-to-pass changes and one pass-to-fail change**. In the
0.8x strength, 0.4 rad/s, eight-second cell, seed index 15 moved from total
RMS 0.24998435 to 0.25029897 rad/s, crossing the unchanged 0.25 threshold by
a small amount. This is retained as a tradeoff; the threshold was not moved.
The mixer fix preserves roll/pitch priority but does not guarantee lower
total tracking error or improved pass/fail outcomes.

See [failure maps](../results/yaw-envelope/failure_maps.png),
[paired tracking maps](../results/yaw-envelope/tracking_maps.png),
[all trial metrics](../results/yaw-envelope/trials.csv),
[grid summaries](../results/yaw-envelope/grid.csv), and
[provenance](../results/yaw-envelope/metadata.json).

## Validation

The native test suite includes unchanged source utilities, seeded gyro parity,
determinism, freefall, nominal noiseless timestep comparison, observation
parity, mixer-priority regression, and a new check that dwell changes preserve
duration, balanced positive/negative commands, and roll/pitch timing.

An independent artifact audit checked 2,560 unique trial keys, 16 trials in
each of 160 variant-specific cells, all finite recorded values, failure flags,
sample windows, paired seeds, input-array SHA-256, source hashes against the
executed commit, and every paired grid mean. Diagnostic allocation outputs
matched actual SDK motor outputs to at most 8.88e-16 absolute normalized
thrust difference. Plots were regenerated locally from the unchanged raw
measurements to improve layout and add dwell-response curves, then visually
inspected. No simulation settings changed after execution.

The prior nominal timestep check does not establish convergence across this
whole 18-second campaign. A useful next investigation would separate strength's
lift and torque effects and retune yaw gains, with a fresh predeclared design;
neither intervention is included in these results.

## Design and interpretation

Four yaw amplitudes (0.1, 0.2, 0.4, 0.8 rad/s), four dwell times (1, 2, 4, 8 s),
five motor strengths (0.65, 0.8, 1.0, 1.2, 1.6x), two source mixers, and 16
fresh paired seeds give 2,560 flights. Nominal PID gains and throttle 0.4 stay
fixed. Each flight has one neutral second, 16 seconds of alternating yaw,
then one neutral second. Roll/pitch commands repeat the same four-second
pattern regardless of yaw dwell. All dwell settings have equal total time
commanding positive and negative yaw, but longer dwell means fewer reversals.

Failure criteria remain total rate RMS >0.25 rad/s after the first second,
ground crossing, or tilt above 75 degrees. Ground and tracking flags overlap.
These are exploratory criteria, not hardware safety certification.

Active-window tracking diagnostics cover seconds 1 through 17. The original
failure score additionally includes the final neutral second. Segment-tail
yaw error uses the final quarter of each constant-yaw segment. Normalized yaw
error is active yaw RMS divided by command amplitude; passing the absolute
threshold does not necessarily mean close relative tracking.

Before/after tracking means use only pairs without ground crossing in either
variant. This is a selected subgroup, not performance across all flights.
Gray tracking-map cells mean there are no such pairs. Raw trial metrics stop
at ground crossing; tail error is blank when ground crossing occurs before
any tail samples. Dynamics continue mathematically after crossing, without a
contact model; those later states do not count as physical flight data.

Motor strength scales both thrust and reaction torque. Therefore its effect
combines lift, yaw authority, and changed controller response. Weak-motor
ground failures cannot be interpreted as a pure yaw-control instability.

The optimistic minimum time for a full yaw reversal is
`2 * amplitude / (0.4133214173 * strength)` seconds, using the previously
verified model torque bound. A longer dwell permits more response time but
does not guarantee tracking; motor lag, feedback response, and competing
roll/pitch demands remain. The bound is not a hardware specification.

## Reproduce

On supported Linux, using Python 3.13.9 and the pinned requirements:

```sh
python -m pip install -r native/requirements-lock.txt
python -m pytest native/tests native/vendor/drone/test_util.py -q
python native/yaw_envelope.py --out results/yaw-envelope-rerun
```

Execution uses actual Elodin 0.21.0 via `World.to_jax`, JAX CPU, 300 Hz
control, and 900 Hz physics. It does not test the native Monte Carlo CLI,
Cranelift backend, or physical hardware. Shared seed indices correlate grid
cells; 16 seeds per cell provide only coarse evidence. Even 0/16 failures
has a pointwise 95% Wilson upper limit of about 19.4%.
