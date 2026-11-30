# Delayed and missing RPM feedback

Completed November 30, 2026. The frozen controller tolerates the tested 30 ms delay and random 20% packet loss, but **does not reliably stay near 10 m with 100 ms delay plus recurring outages**. Both mixers have identical pass/fail outcomes on every matched flight. No settings were retuned.

## Full maneuver passes

Each entry is passes out of 256 **per mixer**: 64 fresh seed indices, two starts and two turn directions. Original and fixed mixers have the same counts below. All cases include stress RPM noise. Motor strengths scale thrust and corrected reaction torque.

| Feedback | 0.8x motors | 1.0x motors | 1.2x motors |
|---|---:|---:|---:|
| Immediate | 256/256 | 256/256 | 256/256 |
| 30 ms delay | 256/256 | 256/256 | 256/256 |
| 100 ms delay | 256/256 | 255/256 | 134/256 |
| 20% random loss | 256/256 | 256/256 | 256/256 |
| 200 ms outages | 234/256 | 226/256 | 224/256 |
| 100 ms delay + outages | 205/256 | 122/256 | 93/256 |

## Height band versus settling

The height-band column counts flights that stayed between 9.5 and 10.5 m for the whole maneuver. Full passes also require final-second height error <=0.1 m, vertical speed <=0.1 m/s and the existing yaw/tilt checks. Counts below pool both mixers and all strengths.

| Feedback | Height-band passes / 1,536 | Full passes / 1,536 | Overall height range (m) |
|---|---:|---:|---:|
| Immediate | 1,536 | 1,536 | 9.512-10.316 |
| 30 ms delay | 1,536 | 1,536 | 9.506-10.318 |
| 100 ms delay | 1,290 | 1,290 | 9.398-10.734 |
| 20% random loss | 1,536 | 1,536 | 9.519-10.315 |
| 200 ms outages | 1,536 | 1,368 | 9.506-10.339 |
| 100 ms delay + outages | 906 | 840 | 9.213-13.192 |

All 9,216 flights passed yaw checks and had no ground crossings. The 100 ms delay produced 246 height-band failures, predominantly at 1.2x motor strength. Recurring outages alone produced 168 settling failures while all flights stayed in the height band. Combined delay/outages produced 630 height-band failures and 132 settling failures, with overlap; 696 flights failed overall.

Even the passing 30 ms condition has only about 6.4 mm of worst-case lower-height margin. These results do not establish a safe latency threshold between 30 and 100 ms, or reliability beyond the tested seeds. Shared seeds and paired conditions are not independent statistical samples.

![Height range by transport and strength](../results/rpm-transport/comparison.png)

## What the worst trace shows

The largest excursion was 13.1918 m with 1.2x motors starting stopped, positive turn, original mixer, seed index 36 (noise seed 3440223767). The controller held an approximately 30 RPM initial reading while the real motors spun up. Around 0.103 s, actual end-of-tick RMS RPM was about 18,470 while the received value was still about 30, and throttle remained at maximum. After fresh delivery around 0.303 s, throttle dropped to zero, but upward speed was already about 3.57 m/s.

This is consistent with stale low RPM driving excessive startup compensation. The strength observer also consumes stale RPM without matching its timestamp to velocity, so observer bias is another plausible contributor. These traces do not isolate the two effects; a separate development-seed ablation is needed before choosing a fix. Recurring held noisy readings also coincide with the settling failures.

![Worst startup trace](../results/rpm-transport/worst-case.png)

Next: make startup compensation and the strength observer aware of sample age, tune or compare policies only on new development seeds, then freeze and evaluate on another unseen seed set. Keep the current height/settling requirements. This is an application telemetry/controller limitation, not evidence of a new upstream Elodin bug.

## Reproduction and verification

- [Predeclared design](rpm-transport-plan.md): master seed 20261214, 64 fresh indices, frozen startup braking 8/s and yaw lead 1.2, corrected torque physics, stress RPM noise, existing disturbed-start and sensor noise distributions.
- Fixed delays are 9/30 ticks at 300 Hz. Random whole-frame loss is seeded independently; realized loss fractions were 19.07-20.94%. The outages remove arrivals in [0.1,0.3) seconds of every second: 1,800 of 8,922 packets per flight. Maximum reading age is 300 ms with combined faults.
- Noise is added before buffering. Missing packets hold the last received noisy sample, not a newly sampled value or true RPM. Initial delay prehistory is filled with the first acquired sample; this is not a cold-sensor startup model. Burst phase is fixed, not randomized.
- [Native CI run 46523429107](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46523429107) passed all 18 jobs at source `08f61ec067b9aa12de70d421393504ed1f4c4f25`. Each job passed the same 49 distinct tests, including sample/hold timing, packet-loss behavior, native immediate-feedback trajectory parity and active delay integration.
- Local independent audit passed: all 54 input/score/trace hashes, all 9,216 conditions, paired inputs, source identity, separation from prior saved seeds, band/settling acceptance, packet counts/ages, and retained height extrema.
- Lowest/highest traces per condition are saved at 30 Hz plus final/extrema samples. Flight metrics are computed at full rate; low height also uses the 900 Hz latched minimum. Trace columns 29:33 are delivered RPM, 33 age, 34 cumulative drops, 35 current drop flag and 36 sample count. True RPM columns 20:24 are end-of-tick values, slightly later than the controller input.

Run `python native/rpm_transport_sweep.py --profile delay100_burst200 --strength 0.8` in the pinned Linux environment to reproduce one worker; `python native/rpm_transport_report.py` regenerates the audit and plots from saved files.

[Summary](../results/rpm-transport/summary.json) | [Detailed cells](../results/rpm-transport/cells.csv) | [Validation](../results/rpm-transport/validation.json)

These are Elodin 0.21.0/JAX CPU simulations with synthetic fault assumptions and true simulated attitude. No hardware, wind, per-motor asynchronous sampling, variable delay/reordering or random outage phase was tested.
