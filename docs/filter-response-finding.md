# Confirmed upstream defect: LPF frequency-response diagnostic

During follow-up filter/noise analysis for the drone project, an impulse-response
check showed that the pinned drone example's `LPF.freq_response()` reports a
response inconsistent with `LPF.apply()`. The same formula is present on upstream
main at `f2c307d`. Upstream PR: [#1018](https://github.com/elodin-sys/elodin/pull/1018).

At a 20 Hz cutoff and 300 Hz sample rate:

| Input frequency | Original diagnostic gain | Measured filter gain | Corrected diagnostic gain |
|---|---:|---:|---:|
| 0 Hz | 1.000000 | 1.000000 | 1.000000 |
| 20 Hz | 1.018488 | 0.645732 | 0.645732 |
| 100 Hz | 1.631240 | 0.198968 | 0.198968 |
| 150 Hz | 2.441624 | 0.173171 | 0.173171 |

The recurrence is `y[n]=(1-alpha)*y[n-1]+alpha*x[n]`, so its transfer-function
magnitude is `alpha/abs(1-(1-alpha)*exp(-j*w))`. The existing helper instead
returns `1/abs(1-alpha*(1-exp(-j*w)))`.

`native/filter_response_probe.py` drives the unmodified vendored `LPF.apply()`
with an impulse for 2048 samples and evaluates its Fourier sum at the listed
frequencies. It saves the measured response, both formulas, and the vendored
filter's source hash in `results/filter-response/comparison.json`. Run with the
project's JAX/NumPy dependencies; it does not require the Elodin SDK:

```sh
python native/filter_response_probe.py
```

The upstream change consists of the diagnostic formula correction, a recurrence
comment, and `test_filter.py`. Tests cover three cutoffs, two sampling rates,
DC through Nyquist, zero-cutoff bypass, and vector per-axis broadcasting.
The expected response is measured through `apply()`, not computed by copying
the corrected formula into the tests.

[Linux validation](https://github.com/avahsueh1/elodin/actions/runs/46333290358):
original formula **7 failures / 1 pass**; corrected helper and existing drone
utility suite **14 passes**. Ruff formatting and lint passed. Submitted files
match the validated SHA-256 hashes. The temporary fork workflow is absent from
the final upstream diff. Nix/source builds and Cranelift were not run.

This is an analysis-helper bug, not a flight-controller or SDK integrator fix.
It does not alter `apply()`, explain the startup height dips, or improve prior
maneuver scores. The vendored snapshot and all previous flight artifacts remain
unchanged. Our altitude-hold startup limitations remain application work rather
than an established upstream defect. The PR is open for review, not merged.
