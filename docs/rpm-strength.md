# Noisy motor RPM feedback and unknown motor-strength variation

Completed November 30, 2026. **The frozen controller tolerates these RPM-noise
levels at nominal strength, but does not hold altitude under an unknown 20%
motor-strength change.** Both mixers have the same complete pass/fail outcomes.

## Results

There are 128 flights per mixer in each row below. Counts pool both directions;
height ranges cover both mixers, whose rounded extrema coincide. "Hover" means
perturbed hover-thrust initialization, not a perfect hovering state.

| Strength | RPM feedback | Start | Original passes | Fixed passes | Full-flight height range (m) |
|---|---|---|---:|---:|---:|
| 0.8x | Exact | Stopped | 0/128 | 0/128 | 8.85079-10.09459 |
| 0.8x | Moderate | Stopped | 0/128 | 0/128 | 8.84265-10.09459 |
| 0.8x | Stress | Stopped | 0/128 | 0/128 | 8.82236-10.09459 |
| 0.8x | Exact | Hover | 0/128 | 0/128 | 8.86630-10.10000 |
| 0.8x | Moderate | Hover | 0/128 | 0/128 | 8.86531-10.10039 |
| 0.8x | Stress | Hover | 0/128 | 0/128 | 8.85456-10.10106 |
| 1.0x | Exact | Stopped | 128/128 | 128/128 | 9.66879-10.10156 |
| 1.0x | Moderate | Stopped | 128/128 | 128/128 | 9.65678-10.10306 |
| 1.0x | Stress | Stopped | 128/128 | 128/128 | 9.62884-10.10736 |
| 1.0x | Exact | Hover | 128/128 | 128/128 | 9.83855-10.15138 |
| 1.0x | Moderate | Hover | 128/128 | 128/128 | 9.82366-10.15554 |
| 1.0x | Stress | Hover | 128/128 | 128/128 | 9.78797-10.16392 |
| 1.2x | Exact | Stopped | 0/128 | 0/128 | 9.80745-10.67514 |
| 1.2x | Moderate | Stopped | 0/128 | 0/128 | 9.80695-10.67624 |
| 1.2x | Stress | Stopped | 0/128 | 0/128 | 9.80531-10.67847 |
| 1.2x | Exact | Hover | 0/128 | 0/128 | 9.89538-10.68555 |
| 1.2x | Moderate | Hover | 0/128 | 0/128 | 9.89513-10.68678 |
| 1.2x | Stress | Hover | 0/128 | 0/128 | 9.89452-10.68937 |

Nominal-strength motors pass **1,536/1,536** flights. Stress-level RPM noise
reduces the worst stopped-start lower-band margin from 16.88 cm to 12.88 cm,
but no flight fails. Maximum final height error at nominal strength is 5.07 cm.

At 0.8x, all 1,536 flights violate the lower height band and fail final settling;
mean final absolute height error is 0.873 m, with a worst case of 1.008 m.
At 1.2x, only 38/1,536 stay inside the full-flight height band, and none meet the
final settling requirement; mean final absolute height error is 0.384 m, worst
0.498 m. Those small counts include matched signs/mixers and are descriptive.

All **4,608 yaw tasks pass**, with no ground crossings. Worst yaw overshoot
across the campaign is 2.224 degrees. There are **zero complete pass/fail changes
in 2,304 mixer pairs**, and zero in 3,072 noisy-versus-exact RPM comparisons.
The binary results do not mean trajectories are identical or noise has no effect.

![Height deviation and complete passes](../results/rpm-strength/comparison.png)

## Why motor-strength mismatch matters

The failure already occurs with exact RPM, isolating it from RPM measurement
noise. The controller continues to convert requested force to RPM with the
nominal thrust coefficient. Its integral term is capped at +/-2, contributing
only +/-0.8 m/s^2 of acceleration correction. Every retained weak-motor trace
ends at the positive integral cap; every retained strong-motor trace ends at
the negative cap. These traces were selected for lowest height, not randomly.

In an ideal level steady hover, compensating a strength multiplier s requires
9.81*(1/s-1) m/s^2 in the nominal force model: +2.4525 at 0.8x, and -1.635 at
1.2x. Both exceed the integral contribution. The remaining correction requires
a persistent position error. This explains the direction and approximate size
of the offsets; it is not an exact prediction of the noisy nonlinear flights.
The weak motor model still supplies about 27.06 N total at maximum PWM against
9.81 N weight, so basic static thrust capacity alone does not explain the failure.

The next experiment should address motor-model calibration or persistent thrust
adaptation, with saturation-aware altitude integration, and evaluate on another
fresh seed set. Merely changing RPM-noise filtering would not remove the
strength-dependent steady offsets shown here. No retuning was done in this run.

## Design

The [predeclared evaluation](rpm-strength-plan.md) freezes startup gain 4 and
yaw lead 1.2 s from the recovery campaign. It does not tune on these results.
Each strength/noise/start/mixer cell contains 128 flights: 64 fresh seed indices
in both turn directions. All 4,608 flights use paired initial disturbances and
gyro/altitude noise. Shared seed indices correlate the cells; pooled counts are
not independent samples or real-world failure probabilities.

Actual thrust and reaction torque are multiplied by 0.8, 1.0, or 1.2. The
controller retains the nominal thrust model and gains. This tests unknown motor
strength mismatch, rather than a controller calibrated for each motor. Hover
initialization alone uses the actual strength to initialize RPM, thrust,
reaction torque, and PWM consistently; sampled pose and velocities remain.

RPM observations are exact, moderately noisy, or stress-level noisy. The latter
two add per-rotor white noise and a fixed per-flight proportional bias:

| Condition | Relative white-noise SD | Additive white-noise SD | Fixed bias SD |
|---|---:|---:|---:|
| Exact | 0 | 0 RPM | 0 |
| Moderate | 2% of actual RPM | 20 RPM | 1% of actual RPM |
| Stress | 5% of actual RPM | 50 RPM | 3% of actual RPM |

White-noise variances add; observations are clamped to nonnegative RPM. Bias
and white noise use separate reproducible random streams, also distinct from
the altitude and gyro streams. The two noise levels share standardized draws.
These are synthetic sensitivity settings, not specifications for a real sensor.
Only startup compensation uses motor-RPM feedback, and it fades to zero by
one second. This does not evaluate continuous RPM feedback, latency or dropouts.

The full-flight height band remains 9.5-10.5 m. Final-second height error must
be at most 0.1 m and vertical speed at most 0.1 m/s. Heading/rate/tilt/ground
requirements and the 9.37-second turn legs are unchanged. Height-band and final
settling results are reported separately because staying within 0.5 m alone
does not imply the full maneuver passes.

## Reproduction and evidence

[Verified Linux run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46475972285):
**39 tests passed in each of three jobs**, followed by 1,536 flights per job.
These are the same 39 tests, not 117 distinct tests. The independent combined
audit also passed locally. Simulation source commit:
`aef1e08b6158a1da857f8745a6b8e33e3c9c7992`.

See [validation and retained-trace diagnostics](../results/rpm-strength/validation.json),
[cell results](../results/rpm-strength/cells.csv),
[all flight scores](../results/rpm-strength/flights.csv), and
[paired comparisons](../results/rpm-strength/paired.csv). Each strength folder
also contains inputs, trace data, per-flight scores, and source/artifact hashes.

Run the `rpm-strength.yml` workflow, or on the locked Linux SDK environment:

```sh
python -m pytest native/tests native/vendor/drone/test_util.py -q
python native/rpm_strength.py --strength 0.8 --out results/rpm-strength/strength-0.8
python native/rpm_strength.py --strength 1 --out results/rpm-strength/strength-1
python native/rpm_strength.py --strength 1.2 --out results/rpm-strength/strength-1.2
python native/rpm_strength_report.py results/rpm-strength
```

The report can run without the SDK. It checks source and artifact hashes,
disjoint seeds from the preceding recovery and robustness campaigns, complete
cell membership, paired inputs, altitude acceptance calculations, and retained
trace envelopes/final heights/PWM limits. Scores use full 300 Hz traces and
900 Hz minimum-height envelopes. Retained diagnostic trajectories are the
lowest-height case per cell, downsampled to 30 Hz plus the final sample; they
must not be used to recompute full-resolution extrema or settling checks.

The simulation uses Elodin `World.to_jax` and `six_dof` on CPU. True attitude is
still supplied to the controller. No hardware, attitude-estimator, wind,
horizontal position-hold, or contact behavior is validated here. Flight after
a ground crossing would not represent a physical collision.
