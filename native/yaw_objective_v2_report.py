"""Fresh-seed objective decomposition and small-command response diagnostics."""

import csv
from pathlib import Path
import numpy as np
from yaw_tuning_analysis import report as base_report, write_csv


def report(out):
    out = Path(out)
    base_report(out)
    rows = list(csv.DictReader((out / "evaluation.csv").open()))
    results = []
    strengths = sorted({float(r["strength"]) for r in rows})
    strategies = ["baseline", "previous", "revised"]
    for strength in strengths:
        for mixer in ["before", "after"]:
            data = [
                r
                for r in rows
                if float(r["strength"]) == strength and r["mixer"] == mixer
            ]

            def key(r):
                return (r["amplitude"], r["dwell"], r["trial"])

            baseline = {key(r): r for r in data if r["strategy"] == "baseline"}
            for strategy in strategies:
                trial = [r for r in data if r["strategy"] == strategy]
                error = float(np.mean([float(r["normalized_yaw_rms"]) for r in trial]))
                response = 0.5 * float(
                    np.mean(
                        [max(0, 1 - float(r["in_phase_response"])) ** 2 for r in trial]
                    )
                )
                failure = 2 * sum(r["failed"] == "True" for r in trial) / len(trial)
                added = (
                    4
                    * sum(
                        r["failed"] == "True" and baseline[key(r)]["failed"] == "False"
                        for r in trial
                    )
                    / len(trial)
                )
                results.append(
                    dict(
                        strength=strength,
                        mixer=mixer,
                        strategy=strategy,
                        normalized_yaw_term=error,
                        response_penalty=response,
                        failure_penalty=failure,
                        newly_failed_penalty=added,
                        objective=error + response + failure + added,
                    )
                )
    write_csv(out / "evaluation_objective.csv", results)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for col, mixer in enumerate(["before", "after"]):
        for strategy in strategies:
            for row, metric in enumerate(["in_phase_response", "tail_yaw_rms"]):
                values = []
                for strength in strengths:
                    data = [
                        r
                        for r in rows
                        if float(r["strength"]) == strength
                        and r["mixer"] == mixer
                        and r["strategy"] == strategy
                        and float(r["amplitude"]) == 0.2
                        and int(r["dwell"]) == 2
                    ]
                    values.append(np.mean([float(r[metric]) for r in data]))
                axes[row, col].plot(strengths, values, "o-", label=strategy)
        for row in range(2):
            axes[row, col].set(
                title=f"{mixer} mixer",
                xlabel="Motor strength",
                ylabel="Mean in-phase response"
                if row == 0
                else "Mean tail yaw RMS (rad/s)",
            )
            axes[row, col].set_xticks(strengths)
            axes[row, col].legend()
            axes[row, col].grid(alpha=0.2)
    fig.suptitle(
        "Small-command check: ±0.2 rad/s, 2-second dwell | 64 fresh seeds per point\nHigher response and lower tail error are better; perfect in-phase response = 1"
    )
    fig.savefig(out / "response_check.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
