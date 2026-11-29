# Why yaw stress failed, and what the mixer fix changes

## Original failure diagnosis

The original campaign's yaw RMS error alone ranged from 0.72624 to 0.85914
rad/s before the fix, already above the 0.25 rad/s total-error threshold in
all 784 trials. All 784 failed tracking; 224 also crossed ground. These are
overlapping reasons, not 784 crashes. The nominal cell's mean total error was
0.77359 rad/s, of which yaw RMS was 0.76879 rad/s and roll/pitch RMS was
0.08606 rad/s. The failure metric was dominated by yaw.

The target asks for a +0.8 to -0.8 rad/s reversal every second. Fitting the
upstream torque data exactly as the simulation does gives a torque coefficient
of 9.81923e-11 N m/RPM². The permitted PWM range maps to 3,414 through 29,215
RPM. With yaw factors [-0.5, -0.5, 0.5, 0.5], the optimistic maximum steady
yaw torque is 0.0826643 N m at nominal motor strength. Dividing by the yaw
inertia of 0.2 kg m² gives 0.413321 rad/s².

Even this optimistic bound requires **3.87 seconds** for a 1.6 rad/s reversal.
At the strongest original grid setting (1.6x), the bound still requires
**2.42 seconds**, longer than the one-second dwell. Motor lag and competing
roll/pitch and lift demands further constrain the response. Equal roll/pitch
inertias remove the yaw gyroscopic cross term for this configuration. This
is a bound for this simulation, not a specification for a physical drone.

The rate trajectory cannot follow those reversals closely even with correct
allocation. Fixing the sign condition does not increase motor torque.

## Follow-up design

The [design committed before execution](mixer-followup-plan.md) uses 32 fresh
paired seed indices, nominal gains/strength, five profiles, and both mixer
variants: 320 flights. Profiles retain original stress, reduce yaw amplitude,
hold yaw instead of reversing, remove roll/pitch commands, or remove yaw.
The original threshold remains unchanged. A separate 882-evaluation mixer
experiment measures allocation for identical controller inputs.

Full-resolution component traces are recorded at 300 Hz. All-flight metrics
and prespecified seed-zero histories are retained. The observer is checked
against the original runner, and diagnostic allocation calculations are
checked against actual source mixer outputs.

## Why the fix can help roll/pitch without fixing yaw tracking

The original `jnp.positive(yaw * yaw_factor)` is numeric identity. In a condition,
both positive and negative nonzero values are true. The old code therefore
uses upper headroom for motors whose thrust needs to decrease, even when the
lower bound is more restrictive. It can allocate too much yaw, then scale all
three axes down to fit the available motor range.

The fix tests `yaw * yaw_factor > 0.0`. It clips yaw against the appropriate
upper or lower headroom first. This can preserve requested roll/pitch by
allocating less yaw. It is a priority correction, not a promise of lower yaw
error or better performance for every trajectory.

## Results

[Successful Linux run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46231923823),
experiment commit `bb98c3d`. All 12 checks passed in 35.41 seconds. The complete
320-flight and 882-evaluation campaign passed. No follow-up flight crossed
ground or exceeded the tilt limit, so these means include every trial.

| Profile | Failures in each variant | Mean yaw RMS before / after (rad/s) | Mean roll/pitch RMS before / after (rad/s) |
|---|---:|---:|---:|
| Original ±0.8 alternating yaw | 32/32 | 0.76444 / 0.76341 | 0.08664 / 0.08262 |
| Smaller ±0.2 alternating yaw | 0/32 | 0.19009 / 0.19004 | 0.07531 / 0.07450 |
| Hold +0.8 yaw | 32/32 | 0.34413 / 0.34738 | 0.07909 / 0.07498 |
| Original yaw, no roll/pitch command | 32/32 | 0.76478 / 0.76408 | 0.00594 / 0.00619 |
| Roll/pitch only | 0/32 | 0.01303 / 0.01309 | 0.07238 / 0.07215 |

The smaller command passes without changing the failure threshold. Removing
roll/pitch commands does not solve the large alternating-yaw error. Holding
yaw gives the vehicle time to settle: mean yaw RMS during the final second
is 0.00409 before and 0.00428 rad/s after. The full-window failure includes the
initial acceleration transient; it does not imply sustained instability.
These comparisons support insufficient yaw response speed as the dominant
reason for the original all-fail result.

For original stress at nominal settings, mean roll/pitch RMS improves 4.64%,
and all 32 paired trials improve on that measure. The fraction of scored
ticks with common RPY allocation scale below one falls from **79.12% to 0.88%**;
mean scale rises from 0.74750 to 0.99775. This scale is the multiplier applied
to the normalized roll/pitch/yaw mix before PWM conversion, not motor RPM or
physical tracking accuracy. Yaw clipping becomes slightly more frequent,
consistent with clipping yaw first to preserve the other axes.

There are tradeoffs: held-yaw roll/pitch error improves 5.20%, but yaw RMS
worsens from 0.34413 to 0.34738 rad/s and total RMS worsens slightly. In the
yaw-only profile, the small residual roll/pitch error increases from 0.00594
to 0.00619 rad/s (23/32 pairs worsen). The fix is not a universal tracking gain.

In the mixer-only probe, identical requested inputs (roll 0.2, pitch 0.1,
yaw 0.8, throttle 0.2) allocate:

| Variant | Roll | Pitch | Yaw |
|---|---:|---:|---:|
| Before | 0.10 | 0.05 | 0.40 |
| After | 0.20 | 0.10 | 0.25 |

These are normalized allocation units. The fix preserves the requested roll
and pitch while giving yaw less authority. At throttle 0.6, both variants
preserve roll/pitch across the tested yaw range for these inputs, confirming
that the effect depends on headroom.

![Identical-input mixer comparison](../results/mixer-followup/static_roll_preservation.png)
![Mean axis tracking errors](../results/mixer-followup/axis_errors.png)

See [full-resolution seed-zero trajectory plots](../results/mixer-followup/yaw_and_allocation.png),
[all flight metrics](../results/mixer-followup/flights.csv),
[mixer-only evaluations](../results/mixer-followup/static_mixer.csv), and
[complete summaries](../results/mixer-followup/summary.json).
The seed-zero example was selected before execution; it is not a typicality claim.

Independent artifact checks confirmed 320 unique flight keys, paired seeds,
finite metrics, the saved-input hash, failure flags, and all 10 representative
traces against their per-flight RMS values. Diagnostic linear-thrust outputs
agreed with the real SDK mixer to a maximum absolute difference of 8.88e-16
across flight ticks; all 882 static evaluations also passed comparison.
The three figures were visually checked; static plots use a common vertical
scale to avoid magnifying floating-point noise at throttle 0.6.

These results describe 32 seeds at nominal gains and strength, not the whole
original grid. Profile comparisons reuse seeds. No confidence or general
hardware reliability claim is made. The most useful next study would vary
yaw amplitude and dwell time against this torque bound, then check whether
the behavior persists across motor strength and finer physics timesteps.

## Reproduce

With Python 3.13.9 and the pinned native requirements on supported Linux:

```sh
python -m pytest native/tests native/vendor/drone/test_util.py -q
python native/followup.py --out results/mixer-followup-rerun
```

Execution uses Elodin 0.21.0 `World.to_jax` on JAX CPU. The original experiment
code and vendored source are unchanged. No computer-use automation, native
Monte Carlo CLI, Cranelift run, or hardware is involved.
