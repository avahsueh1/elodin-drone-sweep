# Response-aware yaw tuning on fresh seeds

This follow-up changes the tuning objective after the [first search](yaw-tuning.md)
lowered average yaw RMS partly through under-response and added failures.
The [new objective and evaluation plan](yaw-objective-v2-plan.md) were committed
before applying the selector and running the new evaluation set.

## Results: the guardrails worked, but tracking barely improved

The [Linux run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46307739815)
completed all **9,216 new evaluation flights**, with **18 checks passing** in
31.88 seconds. Simulation commit: `1981399`. The existing 10,560 training
flights were reused, not counted as new runs.

The new selection is conservative:

| Motor strength | Selected P | Selected I | Selected D | Eligible candidates |
|---|---:|---:|---:|---:|
| 0.8x | 2.5 | 0 | 0.01 | 6/55 |
| 1.0x | 2.5 | 0 | 0.01 | 7/55 |
| 1.2x | 2.5 | 0 | 0.01 | 5/55 |
| 1.6x | 2.5 | 0.02 | 0.01 | 5/55 |

This removes integral action at the three lower strengths and retains the
original controller at 1.6x. It rejects the previous low-P setting because
that setting violates response and tail-error limits on training data.

| Gain strategy | Failures, before mixer | Failures, after mixer | Additional failures vs original gains |
|---|---:|---:|---:|
| Original baseline | 1,024/1,536 | 1,024/1,536 | 0 |
| Previous objective | 1,059/1,536 | 1,057/1,536 | 68 across both mixers |
| Revised objective | 1,024/1,536 | 1,024/1,536 | 0 |

The revised gains preserve every individual baseline pass/fail outcome,
not just the aggregate count: zero pass-to-fail and zero fail-to-pass changes.
They avoid all 68 new failures introduced by the previous selection on these
same seeds. All failures are tracking failures; there are no ground crossings
or tilt-limit exceedances in this evaluation.

However, the new yaw-error improvements are tiny: mean normalized yaw RMS
improves by only about **0.03-0.06%** at strengths 0.8-1.2x, and is exactly
unchanged at 1.6x. All 0.2 rad/s baseline/revised profiles pass; all 0.4 and
0.8 rad/s profiles fail the original full-window criterion. This rule avoids
the earlier undesirable tradeoff; it does not solve the rapid-reversal task.

### Responsiveness is preserved rather than traded away

At nominal strength, corrected mixer, 0.2 rad/s amplitude, and two-second dwell:

| Strategy | Mean yaw RMS (rad/s) | Mean tail yaw RMS (rad/s) | Mean in-phase response | Failures |
|---|---:|---:|---:|---:|
| Original | 0.18544 | 0.04945 | 0.23731 | 0/64 |
| Previous objective | 0.20976 | 0.19376 | 0.02934 | 5/64 |
| Revised objective | 0.18507 | 0.04988 | 0.23807 | 0/64 |

The revised selection keeps approximately the original response in this case.
The previous selection has much weaker response and worse settling error.
Across all 48 revised profile/strength/mixer groups, the worst mean response
change relative to baseline is -0.00104, the largest mean tail-error increase
is 1.83%, and the largest mean roll/pitch increase is 0.064%. These satisfy
the predeclared training guard levels on this held-out sample too, but do
not constitute a guarantee for future conditions.

![Response and tail-error comparison](../results/yaw-tuning-v2/response_check.png)

An important limit of the design: **penalty weights alone are insufficient**.
At 1.6x on the new seeds, the previous setting has a lower weighted score
than baseline despite worse response. The hard response/tail constraints
are what exclude it from selection. This is evidence for treating those
requirements as constraints, rather than claiming this particular weighted
sum fully captures good control performance.

### Mixer comparison at identical revised gains

The corrected mixer lowers active roll/pitch RMS in all **1,536 matched pairs**
using the revised gains. Mean roll/pitch RMS falls from 0.094202 to 0.090373
rad/s. There are no mixer-induced pass/fail changes under these gains.
The corresponding original-gain means are 0.094198 and 0.090362 rad/s,
confirming that the new gain schedule's effect is very small.

Under the previous objective's gains, the corrected mixer saves two trials
relative to the old mixer, but that strategy still adds 33 failures versus
original gains with the corrected mixer. Both mixers exhibit the same broad
conclusion: the revised rule avoids harmful under-response without yielding
a meaningful rapid-reversal improvement. Original gains remain the defaults.

## Validation and artifacts

The new selection tests reject newly failed pairs even if total failure count
stays constant, reject under-response and worse tail error, and verify that
baseline remains the fallback when alternatives add failures. Existing native
parity, streaming-observer, noise, source utility, and physics checks passed.

An independent audit reproduced the frozen selection from the training CSV
alone, verified training/input/source/selection hashes and all 9,216 unique
trial keys, and checked failure flags, finite values, scoring windows, paired
seeds, and profile means. New gyro seeds were disjoint from all earlier native
campaigns checked. The log records selection before new inputs are generated.
The objective decomposition and response plot were generated from unchanged
evaluation rows after simulation and visually inspected.

Artifacts: [candidate scores and rejection reasons](../results/yaw-tuning-v2/candidate_scores.csv),
[frozen gains](../results/yaw-tuning-v2/selected.json),
[fresh evaluation rows](../results/yaw-tuning-v2/evaluation.csv),
[per-profile results](../results/yaw-tuning-v2/cells.csv),
[paired changes](../results/yaw-tuning-v2/paired.csv),
[mixer comparison](../results/yaw-tuning-v2/mixer_comparison.csv),
[weighted score decomposition](../results/yaw-tuning-v2/evaluation_objective.csv),
[overall plots](../results/yaw-tuning-v2/heldout_comparison.png), and
[provenance](../results/yaw-tuning-v2/metadata.json).

## What changed

The objective is normalized yaw RMS plus penalties for response deficit,
failure rate, and newly failed paired trials. A response deficit measures how
far the in-phase yaw response is below one. The score is:

`mean(yaw RMS / amplitude) + 0.5 * mean(max(0, 1-response)^2)`
`+ 2 * failure fraction + 4 * newly failed fraction`.

Eligibility also rejects newly failed training pairs, ground crossings,
increased tilt failures, mean roll/pitch RMS over 102% of baseline in any
profile/mixer group, response more than 0.01 below baseline, or tail yaw RMS
over 105% of baseline. Baseline is always a candidate. These are training
guards, not promises on future seeds.

The 10,560 prior training flights are reused; they were not run again. Their
55 candidate settings per strength are unchanged. The earlier held-out data
motivated this revised objective but are not used to rank candidates. Gain
selections are frozen before generating 64 fresh seed indices (master seed
20261203). Original gains, the previous frozen selection, and the revised
selection are evaluated together with both mixers: 9,216 new flights.

Each strength gets one selected gain set shared by both mixers. This makes
the mixer comparison use identical gains. Original yaw gains remain the
default: P=2.5, I=0.02, D=0.01. The previous selected gains are P=0.25, I=0,
D=0.1 for every strength.

Flight design is unchanged: motor strengths 0.8/1.0/1.2/1.6x; yaw amplitudes
0.2/0.4/0.8 rad/s; one- and two-second dwell; 18-second flights with seconds
1-17 active; fixed roll/pitch commands, gains and throttle; original noise
and initial-condition distributions. The full tracking failure score also
includes the final neutral second. Failure criteria remain total rate RMS
above 0.25 rad/s, ground crossing, or tilt above 75 degrees.

## Reproduce and scope

On supported Linux with Python 3.13.9:

```sh
python -m pip install -r native/requirements-lock.txt
python -m pytest native/tests native/vendor/drone/test_util.py -q
python native/yaw_tuning_v2.py --out results/yaw-tuning-v2-rerun
```

The runner reads the committed original training data and previous selection,
so those files must remain available. Provenance records their LF-normalized
hashes, the newly frozen selection, simulation source hashes, and new input
hashes. SHA-256 of text data normalizes CRLF to LF for Windows/Linux agreement.

Execution uses actual Elodin 0.21.0 through `World.to_jax`, JAX CPU, 300 Hz
control and 900 Hz physics. No source drone dynamics, motor curves, or sensor
filters were altered. This does not test the native CLI, Cranelift backend,
or hardware. The nominal timestep check does not establish convergence for
all settings. Shared seeds correlate profile comparisons; no statistical
significance or globally optimal gain claim is made.

The new objective is a deliberately revised research choice, not an untouched
preregistered hypothesis from the start of the project. Its held-out seeds
are new, but its maneuver families are the same six previously studied cases.
