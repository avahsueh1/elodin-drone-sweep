"""Response- and failure-aware selection; no SDK needed to audit selection."""

import csv
import numpy as np


def read_training(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    k: v
                    if k in ["strategy", "mixer"]
                    else v == "True"
                    if k in ["failed", "ground", "tilt", "tracking"]
                    else int(v)
                    if k
                    in ["candidate", "trial", "dwell", "noise_seed", "active_samples"]
                    else float(v)
                    for k, v in row.items()
                }
            )
    return rows


def select(rows):
    scores = []
    selected = {}
    for strength in sorted({r["strength"] for r in rows}):
        data = [r for r in rows if r["strength"] == strength]

        def key(r):
            return (r["amplitude"], r["dwell"], r["mixer"], r["trial"])

        baseline = {key(r): r for r in data if r["candidate"] == 0}
        groups = sorted({k[:3] for k in baseline})
        for candidate in sorted({r["candidate"] for r in data}):
            trial = {key(r): r for r in data if r["candidate"] == candidate}
            assert trial.keys() == baseline.keys()
            new_failures = sum(
                trial[k]["failed"] and not baseline[k]["failed"] for k in trial
            )
            reasons = []
            if new_failures:
                reasons.append("newly_failed_trial")
            if any(r["ground"] for r in trial.values()):
                reasons.append("ground_crossing")
            for group in groups:
                b = [r for k, r in baseline.items() if k[:3] == group]
                a = [r for k, r in trial.items() if k[:3] == group]
                assert len(a) == len(b) == 4

                def mean(records, metric):
                    return float(np.mean([r[metric] for r in records]))

                if mean(a, "rp_rms") > 1.02 * mean(b, "rp_rms") + 1e-12:
                    reasons.append("roll_pitch_limit")
                if (
                    mean(a, "in_phase_response")
                    < mean(b, "in_phase_response") - 0.01 - 1e-12
                ):
                    reasons.append("response_limit")
                if mean(a, "tail_yaw_rms") > 1.05 * mean(b, "tail_yaw_rms") + 1e-12:
                    reasons.append("tail_limit")
                if sum(r["tilt"] for r in a) > sum(r["tilt"] for r in b):
                    reasons.append("tilt_limit")
            records = list(trial.values())
            first = records[0]
            error = float(np.mean([r["normalized_yaw_rms"] for r in records]))
            response = float(
                np.mean([max(0, 1 - r["in_phase_response"]) ** 2 for r in records])
            )
            failure = sum(r["failed"] for r in records) / len(records)
            newly_failed = new_failures / len(records)
            scores.append(
                dict(
                    strength=strength,
                    candidate=candidate,
                    p=first["p"],
                    i=first["i"],
                    d=first["d"],
                    eligible=not reasons,
                    rejection_reasons=";".join(sorted(set(reasons))),
                    normalized_yaw_term=error,
                    response_penalty=0.5 * response,
                    failure_penalty=2 * failure,
                    newly_failed_penalty=4 * newly_failed,
                    objective=error + 0.5 * response + 2 * failure + 4 * newly_failed,
                )
            )
        candidates = [r for r in scores if r["strength"] == strength]
        assert next(r for r in candidates if r["candidate"] == 0)["eligible"]
        selected[str(strength)] = min(
            (r for r in candidates if r["eligible"]),
            key=lambda r: (r["objective"], r["candidate"]),
        )
    return scores, selected
