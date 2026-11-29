"""Rebuild command-shaping summaries and the prespecified example plot."""

import csv
import json
from pathlib import Path
import numpy as np
from yaw_tuning_analysis import write_csv


def report(out):
    out = Path(out)
    rows = list(csv.DictReader((out / "evaluation.csv").open()))
    strategies = json.loads((out / "metadata.json").read_text())["strategies"]
    summary = []
    for strength in [0.8, 1.0, 1.2, 1.6]:
        for mixer in ["before", "after"]:
            for strategy in strategies:
                data = [
                    r
                    for r in rows
                    if float(r["strength"]) == strength
                    and r["mixer"] == mixer
                    and r["strategy"] == strategy
                ]
                airborne = [r for r in data if r["ground"] == "False"]
                item = dict(
                    strength=strength,
                    mixer=mixer,
                    strategy=strategy,
                    flights=len(data),
                    airborne=len(airborne),
                )
                for flag in ["failed", "shaped_failed", "ground", "tilt"]:
                    item[flag] = sum(r[flag] == "True" for r in data)
                for metric in [
                    "yaw_rms",
                    "shaped_yaw_rms",
                    "reference_deviation_rms",
                    "reference_modified_fraction",
                    "in_phase_response",
                    "rp_rms",
                ]:
                    item[metric] = (
                        float(np.mean([float(r[metric]) for r in airborne]))
                        if airborne
                        else None
                    )
                summary.append(item)
    write_csv(out / "reference_comparison.csv", summary)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trace = np.load(out / "representative_traces.npz")
    ticks = np.arange(5400)
    t = (ticks + 1) / 300
    raw = np.where(
        (ticks >= 300) & (ticks < 5100),
        0.8 * np.where(((ticks // 300 - 1) % 2) == 0, 1, -1),
        0,
    )
    fig, axes = plt.subplots(
        3, 2, figsize=(12, 9), sharex=True, sharey=True, constrained_layout=True
    )
    for col, mixer in enumerate(["before", "after"]):
        for row, strategy in enumerate(strategies):
            values = trace[f"{mixer}_{strategy}"]
            ax = axes[row, col]
            ax.plot(t, raw, color="gray", alpha=0.6, lw=1, label="Original request")
            ax.plot(
                t, values[:, 3], color="#d08800", lw=1.3, label="Controller reference"
            )
            ax.plot(t, values[:, 2], color="#007ca8", lw=1.3, label="Actual yaw rate")
            ax.set(
                title=f"{mixer} mixer | {strategy}",
                ylabel="Yaw rate (rad/s)",
                xlabel="Time (s)",
                ylim=(-0.9, 0.9),
            )
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(
        "Prespecified seed 0 | nominal motors | ±0.8 rad/s, 1 s reversals\nOriginal gains; clipping target slope changes the requested motion"
    )
    fig.savefig(out / "reference_traces.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
