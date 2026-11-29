"""Selection and reporting without an SDK dependency."""

import csv
import json
from pathlib import Path
import numpy as np

METRICS = [
    "yaw_rms",
    "rp_rms",
    "tail_yaw_rms",
    "normalized_yaw_rms",
    "in_phase_response",
    "mean_rpy_scale",
]


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def select_candidates(rows):
    scores = []
    selected = {}
    for strength in sorted({r["strength"] for r in rows}):
        data = [r for r in rows if r["strength"] == strength]
        baseline = [r for r in data if r["candidate"] == 0]

        def group(r):
            return (r["amplitude"], r["dwell"], r["mixer"])

        groups = sorted({group(r) for r in baseline})
        for candidate in sorted({r["candidate"] for r in data}):
            trial = [r for r in data if r["candidate"] == candidate]
            eligible = not any(r["ground"] for r in trial)
            for key in groups:
                b = [r for r in baseline if group(r) == key]
                a = [r for r in trial if group(r) == key]
                assert len(a) == len(b) == 4
                eligible &= (
                    np.mean([r["rp_rms"] for r in a])
                    <= 1.02 * np.mean([r["rp_rms"] for r in b]) + 1e-12
                )
                for flag in ["ground", "tilt"]:
                    eligible &= sum(r[flag] for r in a) <= sum(r[flag] for r in b)
            first = trial[0]
            scores.append(
                dict(
                    strength=strength,
                    candidate=candidate,
                    p=first["p"],
                    i=first["i"],
                    d=first["d"],
                    eligible=bool(eligible),
                    objective=float(np.mean([r["normalized_yaw_rms"] for r in trial])),
                )
            )
        candidates = [r for r in scores if r["strength"] == strength]
        assert next(r for r in candidates if r["candidate"] == 0)["eligible"]
        selected[str(strength)] = min(
            (r for r in candidates if r["eligible"]),
            key=lambda r: (r["objective"], r["candidate"]),
        )
    return scores, selected


def report(out):
    out = Path(out)
    metadata = json.loads((out / "metadata.json").read_text())
    strategies = metadata.get("strategies", ["baseline", "inverse", "tuned"])
    trials_per_cell = metadata.get("evaluation_trials_per_cell", 32)
    with (out / "evaluation.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = sorted(
        {(r["strength"], r["amplitude"], r["dwell"], r["mixer"]) for r in rows},
        key=lambda k: tuple(float(x) for x in k[:3]) + (k[3],),
    )
    paired = []
    cells = []
    for strength, amplitude, dwell, mixer in groups:
        data = [
            r
            for r in rows
            if (r["strength"], r["amplitude"], r["dwell"], r["mixer"])
            == (strength, amplitude, dwell, mixer)
        ]
        baseline = {r["trial"]: r for r in data if r["strategy"] == "baseline"}
        for strategy in strategies:
            a = {r["trial"]: r for r in data if r["strategy"] == strategy}
            assert len(a) == len(baseline) == trials_per_cell
            keep = [j for j in a if a[j]["ground"] == baseline[j]["ground"] == "False"]
            cell = dict(
                strength=float(strength),
                amplitude=float(amplitude),
                dwell=int(dwell),
                mixer=mixer,
                strategy=strategy,
                p=float(a["0"]["p"]),
                i=float(a["0"]["i"]),
                d=float(a["0"]["d"]),
                flights=len(a),
                paired_airborne=len(keep),
            )
            for flag in ["failed", "ground", "tilt"]:
                cell[flag] = sum(r[flag] == "True" for r in a.values())
            for metric in METRICS:
                cell[metric] = (
                    float(np.mean([float(a[j][metric]) for j in keep]))
                    if keep
                    else None
                )
                cell[metric + "_delta"] = (
                    float(
                        np.mean(
                            [
                                float(a[j][metric]) - float(baseline[j][metric])
                                for j in keep
                            ]
                        )
                    )
                    if keep
                    else None
                )
            cell["fail_to_pass"] = sum(
                baseline[j]["failed"] == "True" and a[j]["failed"] == "False" for j in a
            )
            cell["pass_to_fail"] = sum(
                baseline[j]["failed"] == "False" and a[j]["failed"] == "True" for j in a
            )
            cells.append(cell)
            if strategy != "baseline":
                for j in a:
                    assert a[j]["noise_seed"] == baseline[j]["noise_seed"]
                    paired.append(
                        dict(
                            strength=strength,
                            amplitude=amplitude,
                            dwell=dwell,
                            mixer=mixer,
                            strategy=strategy,
                            trial=j,
                            both_airborne=j in keep,
                            yaw_delta=float(a[j]["yaw_rms"])
                            - float(baseline[j]["yaw_rms"]),
                            rp_delta=float(a[j]["rp_rms"])
                            - float(baseline[j]["rp_rms"]),
                            before_failed=baseline[j]["failed"],
                            after_failed=a[j]["failed"],
                        )
                    )
    write_csv(out / "cells.csv", cells)
    write_csv(out / "paired.csv", paired)
    mixer_rows = []
    for strength in sorted({r["strength"] for r in rows}, key=float):
        for strategy in strategies:
            data = [
                r
                for r in rows
                if r["strength"] == strength and r["strategy"] == strategy
            ]

            def key(r):
                return (r["amplitude"], r["dwell"], r["trial"])

            before = {key(r): r for r in data if r["mixer"] == "before"}
            after = {key(r): r for r in data if r["mixer"] == "after"}
            assert before.keys() == after.keys()
            assert all(
                before[k]["noise_seed"] == after[k]["noise_seed"] for k in before
            )
            keep = [
                k
                for k in before
                if before[k]["ground"] == after[k]["ground"] == "False"
            ]
            item = dict(
                strength=float(strength),
                strategy=strategy,
                pairs=len(before),
                paired_airborne=len(keep),
                fail_to_pass=sum(
                    before[k]["failed"] == "True" and after[k]["failed"] == "False"
                    for k in before
                ),
                pass_to_fail=sum(
                    before[k]["failed"] == "False" and after[k]["failed"] == "True"
                    for k in before
                ),
            )
            for metric in ["yaw_rms", "rp_rms", "in_phase_response", "mean_rpy_scale"]:
                for variant, values in [("before", before), ("after", after)]:
                    item[f"{variant}_{metric}"] = (
                        float(np.mean([float(values[k][metric]) for k in keep]))
                        if keep
                        else None
                    )
            mixer_rows.append(item)
    write_csv(out / "mixer_comparison.csv", mixer_rows)
    summary = []
    for strength in sorted({r["strength"] for r in cells}):
        for mixer in ["before", "after"]:
            for strategy in strategies:
                c = [
                    r
                    for r in cells
                    if r["strength"] == strength
                    and r["mixer"] == mixer
                    and r["strategy"] == strategy
                ]
                summary.append(
                    dict(
                        strength=strength,
                        mixer=mixer,
                        strategy=strategy,
                        flights=sum(r["flights"] for r in c),
                        failures=sum(r["failed"] for r in c),
                        ground=sum(r["ground"] for r in c),
                        tilt=sum(r["tilt"] for r in c),
                        mean_normalized_yaw_rms=float(
                            np.mean([r["normalized_yaw_rms"] for r in c])
                        )
                        if all(r["paired_airborne"] == trials_per_cell for r in c)
                        else None,
                        fail_to_pass=sum(r["fail_to_pass"] for r in c),
                        pass_to_fail=sum(r["pass_to_fail"] for r in c),
                    )
                )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    strengths = sorted({r["strength"] for r in cells})
    finite_objectives = [
        r["mean_normalized_yaw_rms"]
        for r in summary
        if r["mean_normalized_yaw_rms"] is not None
    ]
    objective_limits = (
        min([1.0] + finite_objectives) - 0.02,
        max([1.0] + finite_objectives) + 0.02,
    )
    for col, mixer in enumerate(["before", "after"]):
        for strategy in strategies:
            data = [
                r for r in summary if r["mixer"] == mixer and r["strategy"] == strategy
            ]
            axes[0, col].plot(
                strengths,
                [r["mean_normalized_yaw_rms"] for r in data],
                "o-",
                label=strategy,
            )
            axes[1, col].plot(
                strengths,
                [r["failures"] / r["flights"] for r in data],
                "o-",
                label=strategy,
            )
        for row in range(2):
            axes[row, col].set(
                title=f"{mixer} mixer",
                xlabel="Motor strength",
                ylabel="Mean yaw RMS / amplitude" if row == 0 else "Failure fraction",
            )
            axes[row, col].set_xticks(strengths)
            axes[row, col].set_ylim(objective_limits if row == 0 else (0, 1))
            if row == 0:
                axes[row, col].axhline(
                    1.0, color="gray", linestyle="--", label="Zero-rate reference"
                )
            axes[row, col].legend()
            axes[row, col].grid(alpha=0.2)
    fig.suptitle(
        f"Held-out evaluation | {trials_per_cell} fresh seeds × 6 rapid-reversal profiles per point\n"
        + metadata.get("report_subtitle", "Gain strategies shared across both mixers")
    )
    fig.savefig(out / "heldout_comparison.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
