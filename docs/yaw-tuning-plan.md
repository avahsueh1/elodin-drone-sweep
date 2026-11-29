# Yaw PID tuning: fixed training and held-out evaluation design

Committed before running the experiment, November 29, 2026.

Keep the previous 18-second profiles, 300/900 Hz rates, source drone dynamics,
roll/pitch gains, noise distributions, throttle 0.4, and failure criteria.
Test rapid reversals at amplitudes 0.2, 0.4, 0.8 rad/s and dwells 1 and 2 s.
Motor strengths are 0.8, 1.0, 1.2, 1.6x. Exclude 0.65x because its previously
observed fixed-throttle ground failures confound a yaw-only tuning question.
This does not establish whether retuning could rescue 0.65x flight.

Only yaw P/I/D gains vary; no feed-forward, target smoothing, anti-windup,
throttle compensation, or roll/pitch retuning is added.

## Training

For each strength, evaluate 55 candidates: the Cartesian grid
P={0.25,0.5,1,2.5,5,10}, I={0,0.02,0.1}, D={0,0.01,0.1} (54 combinations),
plus the baseline (2.5,0.02,0.01) divided by motor strength. The original
baseline is in the grid and ordered first for deterministic ties. At strength
1, the inverse-strength candidate duplicates baseline intentionally.

Use four training seeds per candidate, master seed 20261201, shared across
strengths, profiles, mixers, and candidates. Total training flights:
55 x 4 strengths x 4 seeds x 6 profiles x 2 mixers = 10,560.

Choose a single candidate per strength, shared by both mixers. Eligibility:
for every profile/mixer combination, mean active roll/pitch RMS may not exceed
baseline by more than 2%, and ground or tilt failure counts may not increase.
Any candidate with a ground crossing is excluded from optimization of tracking
to avoid rewarding truncated trajectories. Baseline must remain eligible;
otherwise stop and reconsider rather than silently change the selection rule.

Among eligible candidates, minimize mean active yaw RMS divided by commanded
amplitude, equally weighted across the six profiles and both mixers. Ties
use candidate order. This is a finite-grid search, not a globally optimal PID.

## Held-out evaluation

Freeze selections before accessing 32 fresh seed indices, master seed 20261202.
Evaluate original, inverse-strength, and chosen gains with both mixers on
all six profiles and four strengths: 4,608 held-out flights. Total 15,168.
Save training trials, candidate scores/eligibility, selected gains, held-out
trials, source/dependency/input hashes, paired comparisons, and plots.

Report yaw and roll/pitch RMS, segment-tail yaw RMS, failures and reasons,
and common RPY allocation scaling. Use active seconds 1 through 17 for these
diagnostics; the unchanged original failure score also includes the last
neutral second. Evaluate tracking changes on pairs without ground crossing
in either compared flight, with sample counts explicit.

Also record in-phase yaw response = mean(actual yaw rate * target yaw rate)
/ mean(target yaw rate squared). Reducing RMS can favor under-response to an
unachievable square wave; this diagnostic helps disclose that possibility.
Zero response gives zero; perfect response gives one. It is not a fitted
frequency response and does not measure phase independently.

Do not change settings after held-out inspection. Use descriptive paired
results, not significance claims or hardware performance claims. The existing
nominal timestep check does not establish convergence over all searched gains.
