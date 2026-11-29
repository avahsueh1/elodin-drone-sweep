# Altitude-hold milestone: fixed design

Nominal motors, noise-free, level start at 10 m, motors initially stopped.
Repeat the existing +/-90-degree planned turn and return, both mixers: four
new 29.74-second flights. Preserve heading gains, trajectory and yaw acceptance.
Use the earlier saved fixed-throttle flights as reference, not a new seed study.

Add true-height/vertical-velocity feedback: acceleration demand 2*(10-z)-2.8*vz
plus 0.4*integral(height error). Integral bounded +/-2 m s with conditional
integration at acceleration saturation. Acceleration command bounded +/-4 m/s².
Add gravity compensation and compensate for tilt using the vertical projection
of body thrust (floor 0.3). Invert the actual RPM-squared thrust fit and measured
RPM/PWM curve to compute an equal-motor collective input. The mixer may alter
that collective under yaw demand; the feedback must correct the resulting error.
No motor pre-spinning, hidden warm-up, yaw retuning, wind, estimator or position hold.

Altitude pass: stay within 10 +/-0.5 m for the entire flight, INCLUDING startup;
final-second height error <=0.10 m and |vertical speed| <=0.10 m/s on every sample.
Use physics-substep min height from the existing envelope for the lower bound,
and control-sample max height for the upper bound (explicit sampling limitation).
Overall pass requires altitude AND the unchanged yaw acceptance at both headings.
Save failures unchanged. Do not relax thresholds after seeing results.
