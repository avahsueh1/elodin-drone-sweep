# First planner milestone: fixed test design

Build and test a nominal-motor, noise-free 90-degree turn, five-second settling
hold, and return with another five-second hold. Repeat both turn signs, both
mixers, and a matched-schedule abrupt heading baseline: eight deterministic
flights. Initial attitude/rates/velocity are zero at 10 m. No gain search or
fresh-seed robustness claim in this first functional milestone.

A quintic heading trajectory starts and ends at zero rate and acceleration.
Requested duration is 2 seconds per leg; extend it using exact analytic extrema
for max yaw rate 0.4 rad/s and max acceleration 25% of the model's optimistic
nominal torque/inertia bound. Round duration upward to a control tick. Expose
requested and planned durations; model motor lag and allocation can still make
this reference difficult. This bound is not an instantaneous feasibility proof.

Controller: true simulated heading feedback gain 0.6/s plus planned yaw-rate
feedforward, yaw rate command limited to +/-0.6 rad/s; roll/pitch leveling gain
2/s. Reuse original rate PID, motor model, 300 Hz control, 900 Hz physics, and
fixed throttle 0.4. No acceleration feedforward, estimator, altitude hold, or
position hold in this milestone. This uses our own outer loop; it does not
exercise upstream attitude_control or claim validation of PR #1017.

Success requires, at BOTH destinations, heading error <=5 degrees and actual
absolute yaw rate <=0.05 rad/s for every sample in the final second of the
five-second hold. Also require no ground crossing, no nonfinite state, peak
tilt <=15 degrees, peak absolute actual yaw rate <=0.8 rad/s. Save unsuccessful
flights too. Report settling time, actual height, references, rates, PWM and
source/input provenance. Thresholds fixed before execution, not selected to
make the planner pass. Further tuning, if necessary, must be labeled separately.
