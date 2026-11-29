# Yaw-only PID retuning across motor strengths

This study tunes yaw P/I/D gains while keeping the roll/pitch controller,
throttle, drone dynamics, noise model, and failure criteria unchanged. The
[design and selection rules](yaw-tuning-plan.md) were committed before execution.
It follows the [amplitude/dwell/strength experiment](yaw-envelope.md).

## Result: a lower search score did not produce a better overall controller

The [Linux run](https://github.com/avahsueh1/elodin-drone-sweep/actions/runs/46304918351)
completed **15,168 flights**, with **16 checks passing** in 27.54 seconds.
Experiment commit: `154d992`. Of these flights, 10,560 were training cases
and 4,608 were held-out evaluations. No held-out flight crossed ground or
exceeded the tilt limit; all failures were tracking failures.

All four independently searched strengths selected the same candidate:
**P=0.25, I=0, D=0.1**, compared with original P=2.5, I=0.02, D=0.01. Thus this
search did not find a distinct strength-dependent gain schedule. P and I are
at their lower search boundaries, and D is at its upper boundary. There were
33 eligible candidates at 0.8x and 34 at each other strength, out of 55.

The selected gains modestly lowered the mean normalized yaw-error objective
on held-out seeds, but increased the number of failures. These experimental
gains are **not adopted as new defaults**.

| Strength | Original failures, either mixer | Tuned failures, before mixer | Tuned failures, after mixer | Objective improvement, after mixer |
|---|---:|---:|---:|---:|
| 0.8x | 128/192 | 144/192 | 142/192 | 0.61% |
| 1.0x | 128/192 | 140/192 | 140/192 | 2.32% |
| 1.2x | 128/192 | 134/192 | 134/192 | 3.38% |
| 1.6x | 128/192 | 128/192 | 128/192 | 4.45% |

Each row per mixer contains six profiles times 32 seeds. Relative to original
gains on the same seeds, the tuned strategy changed **zero failures to passes**
and **66 passes to failures** across both mixers. All additional failures were
in the 0.2 rad/s command cases. Combined failures rose from 1,024/1,536 to
1,090/1,536. These are sampled-grid totals, not real-world failure probabilities.

The inverse-strength strategy did not change any pass/fail outcome. It modestly
improved the objective at 1.2x and 1.6x strength, worsened it at 0.8x, and was
identical to baseline at 1.0x. Neither strategy solved the tested rapid-reversal
problem under the unchanged pass/fail criterion.

![Held-out comparison](../results/yaw-tuning/heldout_comparison.png)

The horizontal reference at normalized yaw RMS 1 corresponds to an actual
yaw rate that remains zero throughout the active commands. It is a diagnostic
reference, not a tested controller. The plot axes are zoomed to show the small
score differences; a score near one still means substantial tracking error.

### The response diagnostic exposes a tradeoff

At nominal strength, with the corrected mixer and 0.2 rad/s commands held for
two seconds, tuning changes mean yaw RMS from **0.18583 to 0.21745 rad/s**,
and tail yaw RMS from **0.04973 to 0.20097 rad/s**. Mean in-phase response
falls from **0.23492 to 0.02338**. Six of the 32 previously passing trials fail.

At 0.8 rad/s and two-second dwell, yaw RMS improves from 0.89492 to 0.79725
rad/s, but tail error worsens from 0.65214 to 0.73756 rad/s and in-phase response
remains only 0.01471 after tuning. The large-command average is reduced toward
the zero-rate reference while responsiveness remains weak. Together these
diagnostics support under-response, rather than successful fast tracking, as
an important part of the apparent RMS gain.

The training objective averaged normalized yaw RMS across amplitudes and
protected roll/pitch, but did not protect each profile's yaw error or failure
count. Its selected low-P setting traded worse small-command behavior for a
lower average score on large, difficult reversals. This is a useful negative
result about that objective, not evidence that all possible yaw PID tuning
must fail. The held-out data were not reused to change the selection rule.

### Comparing mixers at identical gains

Across the 768 matched held-out pairs for each strategy, the corrected mixer
lowered active roll/pitch RMS in every pair:

| Gain strategy | Mean roll/pitch RMS, before | Mean roll/pitch RMS, after | Mixer-induced failure changes |
|---|---:|---:|---|
| Original | 0.094284 | 0.090427 | None |
| Inverse strength | 0.093577 | 0.089751 | None |
| Tuned | 0.088180 | 0.084000 | 2 fail-to-pass, 0 pass-to-fail |

These RMS values are rad/s and averages over the tested strengths/profiles.
The two mixer-induced saves under tuned gains do not make those gains better
than the original controller: the corrected mixer still has 544 failures
with tuned gains versus 512 with original gains across its 768 trials.

Retuning itself lowered mean roll/pitch error in all 24 corrected-mixer
profile/strength cells. For the original mixer it increased it in two cells,
by at most 0.271%; this remained below the training constraint's 2% level.
These observations apply to this held-out sample, not a future guarantee.

## Validation and artifacts

New checks verify original-gain parity against the original simulator,
streaming RMS against full-resolution traces, candidate-grid controls, and
rejection of candidates violating the selection constraints. Existing source
utility, noise, determinism, freefall, and nominal timestep checks also passed.

An independent audit verified all 15,168 unique trial keys, finite fields,
failure flags, active windows, seed pairing, input/source hashes, and disjoint
training/evaluation noise seeds. It reproduced the exact frozen selections
using only training rows and checked all evaluated tuned gains against those
selections. The run log records frozen selection before evaluation. The
plot and direct mixer-comparison table were regenerated from unchanged raw
evaluation data after execution.

Artifacts: [training trials](../results/yaw-tuning/training.csv),
[candidate scores](../results/yaw-tuning/candidate_scores.csv),
[frozen gains](../results/yaw-tuning/selected.json),
[held-out trials](../results/yaw-tuning/evaluation.csv),
[profile-level results](../results/yaw-tuning/cells.csv),
[paired tuning differences](../results/yaw-tuning/paired.csv),
[direct mixer comparison](../results/yaw-tuning/mixer_comparison.csv), and
[provenance](../results/yaw-tuning/metadata.json).

A future study should use a new, predeclared objective that constrains
small-command tracking and responsiveness, then test target shaping or
feed-forward against the physical torque limit on another independent set.
Those changes were not made here, and original default gains remain intact.

## Method and limits

The original yaw gains are P=2.5, I=0.02, D=0.01. For strengths 0.8, 1.0,
1.2, and 1.6x, compare three strategies: original gains, all three gains
divided by motor strength, and a searched setting. The 0.65x regime is not
included because every prior fixed-throttle flight crossed ground; this study
does not determine whether retuning could rescue that regime.

The search evaluates 55 candidates per strength, using four training seeds
on yaw amplitudes 0.2, 0.4, and 0.8 rad/s with one- and two-second dwell. Every
flight lasts 18 seconds with a 16-second active window. The candidate grid
contains the original baseline. Roll/pitch commands keep the same independent
four-second pattern used in the previous campaign.

Each strength gets one chosen setting shared by both mixers. Selection
minimizes average normalized yaw RMS across all six profiles and both mixers,
subject to a training-only constraint: no more than 2% increase in mean
roll/pitch RMS in any profile/mixer group, no increased ground/tilt failure
counts, and no ground crossings. This constraint is not a guarantee on new
seeds. Baseline remains available as a fallback through the candidate search.

Selections are written and hashed before generating the held-out flight
inputs. Evaluation uses 32 fresh seed indices with both mixers and all three
strategies on the same six profiles. Thus it tests new initial conditions and
noise, not unseen maneuvers. Training has 10,560 flights; held-out evaluation
has 4,608. No held-out result is used to revise the chosen gains.

Active yaw/roll/pitch RMS and segment-tail yaw RMS cover the active window.
The original total-rate failure criterion also includes the final neutral
second. In-phase yaw response is mean(actual yaw rate times target yaw rate)
divided by mean(target yaw rate squared). Zero response gives zero and perfect
response gives one; this scalar is not a phase measurement by itself.

Tracking comparisons use matched pairs without ground crossing in either
flight, with counts recorded. Failure totals include all flights. The fixed
threshold is 0.25 rad/s total RMS, 75 degrees tilt, or ground crossing.

These are finite-grid PID search results, not a globally optimal controller
or hardware guidance. Gain choices on a search boundary are not proof that
the boundary value is optimal outside the grid. The tested range and original
sensor filters are retained. No feed-forward, anti-windup, target shaping,
or altitude compensation is added. Shared seeds correlate cases, and no
statistical-significance claim is made.

## Reproduce

On supported Linux, with Python 3.13.9:

```sh
python -m pip install -r native/requirements-lock.txt
python -m pytest native/tests native/vendor/drone/test_util.py -q
python native/yaw_tuning.py --out results/yaw-tuning-rerun
```

This uses the actual Elodin 0.21.0 SDK through `World.to_jax`, JAX CPU,
300 Hz control, and 900 Hz physics. A streaming observer avoids storing every
training trajectory. Baseline parity and observer RMS are checked against
the original runner and its full-resolution trace. The previous nominal
timestep check does not establish convergence for all new gain settings.
