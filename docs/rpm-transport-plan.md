# Delayed and missing RPM feedback: frozen evaluation plan

Use the selected startup braking gain 8/s, adaptive strength observer, corrected
torque physics and existing 90-degree turn/return timing. No retuning on these
results. Both original/fixed mixers, 0.8/1/1.2 motor strength, stopped/hover
starts, both turn directions, 64 paired fresh seed indices (master 20261214).
Stress RPM noise and existing height/velocity/gyro noise remain enabled.
This is 9,216 executions: 512 per transport/strength combination.

Transport profiles at 300 Hz:

* Immediate noisy feedback, as a matched baseline.
* Fixed 30 ms delay (9 ticks).
* Fixed 100 ms delay (30 ticks).
* Independent 20% whole-frame packet loss.
* Recurring 200 ms outages: [100, 300) ms within each second.
* Fixed 100 ms delay plus the same outages.

Noise is sampled at acquisition, before transport. Drops affect arrival of the
whole four-motor frame; last received RPM is held. The first acquired frame
fills the delay prehistory, representing an available initial measurement.
If the first frame is lost the held reading remains zero until delivery.
Thus this does not model a cold sensor that cannot deliver anything for its
first latency interval. Random dropout uses a separate seeded stream, paired
across mixers/strengths/signs/starts. The burst phase is fixed to stress startup,
not a random outage-phase campaign. No stale-reading protection is added.

Keep the original full-flight 9.5-10.5 m band, final-second height error <=0.1 m,
vertical speed <=0.1 m/s, and existing yaw/tilt acceptance. Report altitude-band
and full-maneuver passes separately. Log maximum packet age and total drops.
Save worst-low/high traces per cell, full-rate scores and hashed inputs.
Native Linux SDK CI must pass transport boundary tests, unchanged immediate
trajectory comparison, and the existing suite before evaluation. Audit factorial
coverage, hashes, seed separation, matched outcomes and telemetry after download.

This models packet timing assumptions, not measured device specifications.
