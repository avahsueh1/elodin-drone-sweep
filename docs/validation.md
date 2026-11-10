# Validation of this first version

- Full campaign: 13 x 13 x 32 = 5,408 trials, seed 20261109; no nonfinite states.
- Quick campaign: 5 x 5 x 8 = 200 trials, completed with PNG/CSV/JSON output.
- Four unittest checks passed: mixer symmetry/bounds and positive thrust fit;
  90-degree constant-rate quaternion rotation; deterministic replay and
  nominal two-second 900 Hz vs 1800 Hz substep convergence; Wilson endpoint behavior.
- Convergence tolerances: 0.005 rad/s RMS error and 0.02 m minimum-height change.
  This checks two nominal trials only, not convergence of the entire boundary.
- Failure heatmap visually inspected for readable labels and contour.

Not validated: native SDK execution, native vs fallback trajectory parity,
hardware performance, long flights, or statistical convergence of the boundary.
