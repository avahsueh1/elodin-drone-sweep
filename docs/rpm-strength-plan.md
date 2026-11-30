# Frozen RPM-feedback and motor-strength evaluation

Keep startup gain 4, yaw lead 1.2 s, the altitude/rate/heading gains, and the
9.37-second legs from the completed recovery experiment. No tuning in this run.
Use 64 fresh disturbed/noisy seed indices (master 20261208), both turn signs,
both mixers, and stopped versus hover-thrust starts. Retain every existing
acceptance threshold, including the full-flight 9.5-10.5 m band and final-second
height error <=0.1 m and vertical speed <=0.1 m/s.

Test actual motor thrust and reaction-torque multipliers 0.8, 1.0, 1.2. RPM
dynamics and PWM limits stay unchanged. The controller retains its nominal
motor model and is not told the multiplier. Hover initial conditions alone
use actual strength to initialize physically consistent weight-supporting
RPM/thrust/torque/PWM, while retaining sampled pose/rates/velocity. Stopped
starts remain stopped. This tests unknown strength mismatch, not recalibration.

Three RPM observation conditions: exact, moderate, stress. Per rotor, moderate
adds independent white noise with standard deviation sqrt((0.02*RPM)^2+20^2)
RPM and a fixed per-flight multiplicative bias with sigma 0.01. Stress uses
0.05, 50 RPM, and 0.03 respectively. Clamp measurements to nonnegative RPM.
Use distinct seeded streams for white noise and fixed bias, separate from
gyro and altitude streams. Conditions share standardized random draws. These
are synthetic sensitivity levels, not specifications for a real sensor.

Only the startup compensation reads RPM; it fades out between 0.5 and 1 s.
No latency, dropouts, or estimator noise are added. True attitude is still used.
Existing gyro/altitude noise stays enabled in every condition. Evaluate
3 strengths * 3 RPM conditions * 2 starts * 2 signs * 2 mixers * 64 = 4,608
flights. These share seeds and are not independent failure-probability samples.

Save full-resolution per-flight metrics, paired mixer/noise outcomes, provenance
and input hashes. Retain the lowest-height trajectory per cell, downsampled to
30 Hz plus the final sample; score full 300 Hz traces and 900 Hz minimum-height
envelopes before downsampling. Diagnostic selection occurs after execution.
Compare noise against exact RPM at matched strength and initial state. Report
height-band and final-settling failures separately from yaw failures. Do not
retune after inspecting results or treat a completed run as all flights passing.
