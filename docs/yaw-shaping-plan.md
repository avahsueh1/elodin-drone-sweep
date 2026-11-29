# Torque-limited yaw command shaping: fixed design

Committed before execution, November 29, 2026. Keep original PID gains and
compare unshaped commands with two yaw-reference slew limits: 100% and 50%
of the model's optimistic maximum steady yaw acceleration. The bound is
derived from the pinned RPM/torque fit, actual PWM limits, yaw mixing factors,
yaw inertia, and each trial's motor-strength multiplier (nominal about
0.4133214173 rad/s²). Update reference yaw rate at 300 Hz by clipping its
increment toward the requested yaw rate to ±acceleration_limit/300.

The 50% case reserves half the ideal yaw authority. Neither bound accounts
for instantaneous motor lag or the actual roll/pitch/lift allocation; this
is a necessary torque-capacity limit, not a guaranteed dynamically feasible
trajectory. No feed-forward, gain changes, altitude control, or new dynamics.

Use 64 fresh paired seed indices, master seed 20261204; strengths 0.8, 1.0,
1.2, 1.6x; amplitudes 0.2, 0.4, 0.8 rad/s; dwell 1 and 2 seconds; both source
mixers; all three shaping strategies. Total 9,216 unique 18-second flights.
Reuse the preceding maneuver structure: one neutral second, 16 active seconds,
one neutral second, with the same independent roll/pitch command pattern.

Primary failure criteria remain error relative to the ORIGINAL requested
command: total rate RMS >0.25 rad/s after the first second, ground crossing,
or tilt >75 degrees. The stock score must be overridden because feeding a
shaped target into it would silently make the failure metric easier.

Report raw-command yaw/RP/tail RMS and in-phase response, error relative to
the shaped reference, RMS reference deviation from the original command,
fraction of active time reference differs from request, and peak reference
acceleration. Also show full-window failure against the shaped reference,
explicitly labeled as a different, easier task rather than rescued flights.

Check baseline parity against the original simulator, validate both scoring
references independently from traces, recompute the torque bound from source
data, and verify shaped reference acceleration never exceeds the chosen bound.
Save raw trial metrics, inputs/hashes, metadata, paired summaries, plots, and
prespecified seed-zero traces at nominal strength, amplitude 0.8, dwell 1.
Original commands and prior results remain unchanged. No tuning after results.

Tracking comparisons use pairs without ground crossing in either flight,
with counts disclosed. No hardware or statistical-significance claims; the
existing nominal timestep check does not prove convergence for all conditions.
