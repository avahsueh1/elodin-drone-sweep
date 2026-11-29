"""Descriptive paired summaries and prespecified seed-zero trace plots."""

import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mixer_diagnostics import allocation


def report(out):
    out = Path(out)
    meta = json.loads((out / "metadata.json").read_text())
    rows = list(csv.DictReader((out / "flights.csv").open()))
    summaries = {}
    fields = [
        "rp_rms",
        "yaw_rms",
        "rate_rms",
        "late_yaw_rms",
        "final_second_yaw_rms",
        "yaw_clipped_fraction",
        "rpy_scaled_fraction",
        "mean_rpy_scale",
        "mean_abs_yaw_torque",
    ]
    for profile in meta["profiles"]:
        summary = {}
        paired = {}
        for variant in ["before", "after"]:
            data = [
                r for r in rows if r["profile"] == profile and r["mixer"] == variant
            ]
            paired[variant] = {int(r["trial"]): r for r in data}
            summary[variant] = dict(
                flights=len(data),
                failures=sum(r["failed"] == "True" for r in data),
                ground=sum(r["ground"] == "True" for r in data),
                tilt=sum(r["tilt"] == "True" for r in data),
                **{k: float(np.mean([float(r[k]) for r in data])) for k in fields},
            )
        b, a = paired["before"], paired["after"]
        assert b.keys() == a.keys()
        assert all(b[i]["noise_seed"] == a[i]["noise_seed"] for i in b)
        keep = [i for i in b if b[i]["ground"] == a[i]["ground"] == "False"]
        summary["paired_airborne"] = dict(
            count=len(keep),
            **{
                k + "_delta": float(
                    np.mean([float(a[i][k]) - float(b[i][k]) for i in keep])
                )
                for k in fields
            },
            rp_improved=sum(
                float(a[i]["rp_rms"]) < float(b[i]["rp_rms"]) for i in keep
            ),
        )
        summaries[profile] = summary
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    traces = np.load(out / "seed_zero_traces.npz")
    time = (np.arange(1800) + 1) / 300
    fig, axes = plt.subplots(5, 2, figsize=(13, 15), constrained_layout=True)
    angles = np.pi * np.array([0.25, -0.75, 0.75, -0.25])
    rf, pf = np.sin(angles - np.pi / 2), -np.sin(angles)
    matrix = np.array(
        [
            rf / (2 * abs(rf).max()),
            pf / (2 * abs(pf).max()),
            [-0.5, -0.5, 0.5, 0.5],
            np.ones(4),
        ]
    )
    for row, (profile, plan) in enumerate(meta["profiles"].items()):
        target = np.array(plan)[np.arange(1800) // 300]
        axes[row, 0].plot(time, target[:, 2], "k--", label="command")
        for variant in ["before", "after"]:
            trace = traces[f"{profile}__{variant}"]
            axes[row, 0].plot(time, trace[:, 2], label=variant)
            _, _, _, scale = allocation(trace[:, 3:7], variant == "after", matrix)
            axes[row, 1].plot(time, scale, label=variant, alpha=0.8)
        axes[row, 0].set(title=profile, ylabel="Yaw rate (rad/s)", xlabel="Time (s)")
        axes[row, 1].set(
            title=profile,
            ylabel="Common RPY allocation scale",
            xlabel="Time (s)",
            ylim=(-0.03, 1.03),
        )
        for ax in axes[row]:
            ax.legend()
            ax.grid(alpha=0.2)
    fig.suptitle(
        "Prespecified seed index 0 | nominal gain and motor strength | actual SDK"
    )
    fig.savefig(out / "yaw_and_allocation.png", dpi=150)
    plt.close(fig)
    static = list(csv.DictReader((out / "static_mixer.csv").open()))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, throttle in zip(axes, [0.2, 0.4, 0.6]):
        for variant in ["before", "after"]:
            data = [
                r
                for r in static
                if r["mixer"] == variant
                and float(r["roll"]) == 0.2
                and float(r["pitch"]) == 0.1
                and float(r["throttle"]) == throttle
            ]
            ax.plot(
                [float(r["yaw"]) for r in data],
                [float(r["allocated_roll"]) for r in data],
                label=variant,
            )
        ax.axhline(0.2, color="black", linestyle="--", label="requested roll")
        ax.set(
            title=f"Throttle {throttle:g}; requested pitch 0.1",
            xlabel="Requested yaw (normalized)",
            ylabel="Allocated roll (normalized)",
            ylim=(0, 0.22),
        )
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle("Mixer-only: identical inputs, actual source PWM outputs decoded")
    fig.savefig(out / "static_roll_preservation.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    labels = list(summaries)
    x = np.arange(len(labels))
    for ax, metric in zip(axes, ["rp_rms", "yaw_rms"]):
        for off, variant in [(-0.18, "before"), (0.18, "after")]:
            ax.bar(
                x + off,
                [summaries[p][variant][metric] for p in labels],
                width=0.36,
                label=variant,
            )
        ax.set_xticks(x, labels, rotation=18)
        ax.set(ylabel="Mean RMS error (rad/s)", title=metric)
        ax.legend()
    fig.suptitle(
        "32 fresh paired trials per profile | descriptive means, no confidence intervals"
    )
    fig.savefig(out / "axis_errors.png", dpi=150)
    plt.close(fig)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
