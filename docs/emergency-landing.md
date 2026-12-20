# Autonomous descent after one rotor loses thrust

[Interactive portfolio](https://personal-project-blog-nine.vercel.app/emergency-landing.html) · [Elodin validation and trial data](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/50578297749) · [Controller](../landing.py)

Slowing near the ground reduced median downward speed at contact by 73%. The drone still spun too fast. None of the 4,096 simulated flights met all five targets.

## Results

Each strategy uses the same 256 starts and random sensor draws across four rotor positions. Trial counts include excessive tilt stops. Medians use ground crossings only.

| Strategy | Ground crossings | First four limits met | All five met | Median downward m/s | Median spin °/s |
|---|---:|---:|---:|---:|---:|
| Steady descent | 1,023 | 0 | 0 | 1.369 | 332.9 |
| Slow near ground | 1,023 | 1,022 | 0 | 0.366 | 352.1 |
| Start earlier and slow near ground | 1,023 | 1,021 | 0 | 0.370 | 324.4 |
| Delay recovery by 50 ms and slow near ground | 711 | 680 | 0 | 0.367 | 358.5 |

For the standard slowdown, median lateral speed was 0.099 m/s, median tilt was 3.48° and median horizontal distance at contact was 0.267 m. Median maximum displacement after the fault was 6.56 m among these ground crossings. Returning close to the target does not imply obstacle clearance.

## Protocol

The inherited [spinning recovery model](rotor-out.md) starts near a 10 m hover. At 8 seconds a single rotor permanently loses both thrust and reaction torque. The controller uses a gyro and motor RPM monitor to identify the arm. It assumes the alarm means complete loss. The descent starts automatically once at least 4.5 s have elapsed since the recovery response and estimated tilt is at most 20°. The earlier variant waits at least 1.5 s. A separate variant adds 50 ms before the recovery response.

The velocity loop targets 1.45 m/s downward. The slowdown profile instead targets the smaller of 1.45 and 0.30 + 0.80 × height in meters, floored at 0.30 m/s. The simulation uses a 100 Hz update and a 24 s timeout. Tilt above 75° terminates the flight. At the first step with altitude at or below zero, the trial must have started its automatic descent and meet the following inclusive limits.

1. Downward speed ≤ 0.5 m/s.
2. Lateral speed ≤ 0.5 m/s.
3. Distance from target ≤ 1 m.
4. Tilt ≤ 10°.
5. Absolute body-axis spin ≤ 90°/s.

The CSV field `approach` covers limits 1–4. Only `passed` covers all five. The targets are experimental. Ideal vertical sensors, accurate motor speed readings, known inertia, fixed wind and the absence of rotational air drag limit generalization. There is no impact, landing gear, terrain or post-contact model. A jammed rotor with failed RPM telemetry would need separate evaluation.

## Reproduce

Development seed 47. Evaluation seed 314159. Use Python 3.13.9, NumPy 2.3.4 and the [workflow environment](../.github/workflows/emergency-landing.yml) for the Linux SDK.

```sh
python -m pytest -q test_resilience.py test_fault_hover.py test_rotor_out.py test_landing.py
python landing.py
python landing_summary.py
JAX_ENABLE_X64=true JAX_PLATFORMS=cpu python landing.py --elodin --out results/native-landing
```

NumPy and Elodin shared the controller, sensors and motor model. All 4,096 outcomes, alarm times, descent starts, stop times and verdicts agreed. Absolute differences in the five contact metrics were below 2e-10 in their respective units.

The portfolio uses the NumPy summary and fixed trial 0 per rotor. Plots show 10 Hz tracks starting at the fault and ending at the last sample through termination. Scores use 100 Hz observations. Ignore padded samples after end_s in the tracks archive. The two CSV files in the local package are trials.csv (NumPy) and elodin-trials.csv (Elodin).
