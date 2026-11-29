"""Regenerate mission scores independently from saved flight traces and plot them."""

import json
from pathlib import Path
import numpy as np
from maneuver_plan import Plan, trajectory, score


def report(out):
    out = Path(out)
    metadata = json.loads((out / "metadata.json").read_text())
    rows = json.loads((out / "summary.json").read_text())
    traces = np.load(out / "traces.npz")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        3, 2, figsize=(12, 9), sharex=True, constrained_layout=True
    )
    for col, sign in enumerate([1, -1]):
        data = metadata["plans"][str(sign)]
        plan = Plan(**{k: data[k] for k in Plan.__dataclass_fields__})
        for row in [r for r in rows if r["sign"] == sign]:
            trace = traces[row["case"]]
            actual = score(plan, trace)
            assert all(actual[k] == row[k] for k in actual), row["case"]
            t = trace[:, 0]
            label = f"{row['mixer']} / {row['strategy']}"
            style = "-" if row["strategy"] == "planned" else "--"
            axes[0, col].plot(t, np.degrees(np.unwrap(trace[:, 3])), style, label=label)
            axes[1, col].plot(t, trace[:, 6], style, label=label)
            axes[2, col].plot(t, trace[:, 7], style, label=label)
        ref = trajectory(plan, t)
        axes[0, col].plot(t, np.degrees(ref[:, 0]), "k:", label="Planned heading")
        axes[0, col].plot(
            t,
            np.degrees(trajectory(plan, t, True)[:, 0]),
            color="gray",
            alpha=0.4,
            label="Abrupt request",
        )
        axes[1, col].plot(t, ref[:, 1], "k:", label="Planned yaw rate")
        for ax, ylabel in zip(
            axes[:, col], ["Heading (degrees)", "Yaw rate (rad/s)", "Height (m)"]
        ):
            ax.set(xlabel="Time (s)", ylabel=ylabel)
            ax.grid(alpha=0.2)
            ax.axvline(plan.start + plan.duration, color="gray", alpha=0.5)
            ax.axvline(plan.return_start, color="gray", alpha=0.5)
            ax.axvline(plan.return_start + plan.duration, color="gray", alpha=0.5)
        axes[0, col].set_title(f"{plan.angle_deg:g}° turn and return")
        axes[0, col].legend(fontsize=8)
    fig.suptitle(
        "Deterministic nominal-motor demonstration | fixed throttle, no altitude hold"
    )
    fig.savefig(out / "turn_and_return.png", dpi=160)
    plt.close(fig)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
