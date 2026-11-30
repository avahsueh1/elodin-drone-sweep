# Startup recovery and yaw transient improvement: fixed design

Freeze the existing 10 +/-0.5 m all-flight limit, final-second height/velocity
limits, both yaw-destination limits, and tilt/rate/ground acceptance. Use the same
bounded start distributions and gyro/altitude noise as the robustness campaign.
All flights noisy, nominal motor strength. Each leg remains 9.37 s; no timing
changes, ignored startup window, relaxed thresholds, or sensor truth substitution.

Separate stopped motors from hover-thrust-initialized motors. The latter sets
RPM, thrust, signed reaction torque and PWM consistently for mass*g divided by
the initial thrust vertical projection. Body pose/rates/velocity remain the
sampled disturbances: this is a perturbed hover-thrust state, not exact hovering.
Stopped trials remain genuinely stopped; they are never relabeled as hovering.

Development uses 8 fresh seed indices, master 20261206, both turn signs/mixers
and both initial motor states. Stage 1 compares startup gains 0,1,2,4 with yaw
lead=0. Requested equal-motor RPM is desired RPM plus gain times its difference
from measured root-mean-square motor RPM. Apply weight 1 through 0.5 s, fading
to zero at 1 s. Actual motor/PWM limits remain enforced. Motor RPM is assumed
available exactly; this is a simulation telemetry assumption, not hardware proof.

Stage 1 selection: candidates must introduce no new failed development pair;
minimize total failures, then worst absolute height excursion, then lower gain.
Stage 2 holds the selected startup gain and compares yaw lead times 0,0.4,0.8,
1.2 s. Add lead*planned yaw acceleration to the yaw-rate command before the
existing +/-0.6 rad/s clamp. Keep heading gain and rate PID fixed. Reuse stage-1
lead=0 rows; only the three new lead settings run again. Select among candidates
with no new failures versus recovery-only, minimizing worst destination overshoot
then mean planned-heading RMS, then lower lead. Always retain an eligible baseline.

Freeze selected settings and their file hash before evaluation on 64 unseen
seeds, master 20261207. Evaluate baseline, recovery-only and combined controllers,
both motor initializations, signs, and mixers: 1536 evaluation flights. Development
executes 448 flights (256 startup +192 additional yaw-lead cases). 1984 total
executions; label any identical final strategies if selection retains zero lead.

Save all scores and paired transitions, source/input/selection hashes and full
traces for combined-controller seed zero and the lowest-height trial per cell.
Report baseline versus new settings separately for stopped and hover-thrust starts.
Do not revise a selection after evaluation. Report failures honestly; an executed
experiment is not evidence that every flight passes. No statistical-independence
claim for pooled signs/mixers using shared seed indices.
