"""Failure and paired-airborne tracking surfaces with empty cells explicit."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def report(out):
    out = Path(out)
    meta = json.loads((out / "metadata.json").read_text())
    trials = list(csv.DictReader((out / "trials.csv").open()))
    grid = []
    for strength in meta["strengths"]:
        for amplitude in meta["amplitudes"]:
            for dwell in meta["dwells"]:
                subset = [
                    r
                    for r in trials
                    if float(r["strength"]) == strength
                    and float(r["amplitude"]) == amplitude
                    and float(r["dwell"]) == dwell
                ]
                b, a = [
                    {int(r["trial"]): r for r in subset if r["mixer"] == v}
                    for v in ["before", "after"]
                ]
                assert (
                    len(a) == len(b) == meta["trials_per_cell"] and a.keys() == b.keys()
                )
                assert all(a[i]["noise_seed"] == b[i]["noise_seed"] for i in a)
                keep = [i for i in a if a[i]["ground"] == b[i]["ground"] == "False"]
                row = dict(
                    strength=strength,
                    amplitude=amplitude,
                    dwell=dwell,
                    trials=len(a),
                    paired_airborne=len(keep),
                    optimistic_reversal_seconds=2
                    * amplitude
                    / (meta["nominal_yaw_acceleration_bound"] * strength),
                    fail_to_pass=sum(
                        b[i]["failed"] == "True" and a[i]["failed"] == "False"
                        for i in a
                    ),
                    pass_to_fail=sum(
                        b[i]["failed"] == "False" and a[i]["failed"] == "True"
                        for i in a
                    ),
                )
                for variant, data in [("before", b), ("after", a)]:
                    for flag in ["failed", "ground", "tilt", "tracking"]:
                        row[f"{variant}_{flag}"] = sum(
                            r[flag] == "True" for r in data.values()
                        )
                    for metric in [
                        "active_yaw_rms",
                        "active_rp_rms",
                        "normalized_yaw_rms",
                        "tail_yaw_rms",
                        "mean_rpy_scale",
                        "rpy_scaled_fraction",
                    ]:
                        row[f"{variant}_{metric}"] = (
                            float(np.mean([float(data[i][metric]) for i in keep]))
                            if keep
                            else None
                        )
                row["rp_delta"] = (
                    float(
                        np.mean(
                            [
                                float(a[i]["active_rp_rms"])
                                - float(b[i]["active_rp_rms"])
                                for i in keep
                            ]
                        )
                    )
                    if keep
                    else None
                )
                grid.append(row)
    with (out / "grid.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(grid[0]))
        writer.writeheader()
        writer.writerows(grid)
    summary = {}
    for strength in meta["strengths"]:
        cells = [r for r in grid if r["strength"] == strength]
        summary[str(strength)] = dict(
            flights_per_variant=16 * meta["trials_per_cell"],
            **{
                v + "_" + f: sum(r[v + "_" + f] for r in cells)
                for v in ["before", "after"]
                for f in ["failed", "ground", "tilt", "tracking"]
            },
            fail_to_pass=sum(r["fail_to_pass"] for r in cells),
            pass_to_fail=sum(r["pass_to_fail"] for r in cells),
            paired_airborne=sum(r["paired_airborne"] for r in cells),
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for filename, metrics, titles, limits in [
        (
            "failure_maps.png",
            ["before_failed", "after_failed", "after_ground"],
            [
                "Before: failure fraction",
                "After: failure fraction",
                "After: ground-crossing fraction",
            ],
            [(0, 1)] * 3,
        ),
        (
            "tracking_maps.png",
            ["before_normalized_yaw_rms", "after_normalized_yaw_rms", "rp_delta"],
            [
                "Before: normalized yaw RMS",
                "After: normalized yaw RMS",
                "Roll/pitch RMS change (rad/s)",
            ],
            [(0, 1.2), (0, 1.2), (-0.02, 0.02)],
        ),
    ]:
        fig, axes = plt.subplots(5, 3, figsize=(13, 15), constrained_layout=True)
        for row, strength in enumerate(meta["strengths"]):
            for col, metric in enumerate(metrics):
                ax = axes[row, col]
                cells = [
                    next(
                        r
                        for r in grid
                        if r["strength"] == strength
                        and r["amplitude"] == a
                        and r["dwell"] == d
                    )
                    for a in meta["amplitudes"]
                    for d in meta["dwells"]
                ]
                vals = np.array(
                    [
                        np.nan
                        if r[metric] is None
                        else r[metric] / meta["trials_per_cell"]
                        if metric.endswith(("failed", "ground"))
                        else r[metric]
                        for r in cells
                    ]
                ).reshape(4, 4)
                cmap = plt.get_cmap(
                    "RdBu_r" if metric == "rp_delta" else "magma"
                ).copy()
                cmap.set_bad("#cccccc")
                im = ax.imshow(
                    vals,
                    origin="lower",
                    aspect="auto",
                    vmin=limits[col][0],
                    vmax=limits[col][1],
                    cmap=cmap,
                )
                ax.set_xticks(range(4), meta["dwells"])
                ax.set_yticks(range(4), meta["amplitudes"])
                ax.set(
                    xlabel="Dwell (s)",
                    ylabel="Yaw amplitude (rad/s)",
                    title=f"{strength:g}x motors\n{titles[col]}",
                )
                for i in range(4):
                    for j in range(4):
                        value = vals[i, j]
                        ax.text(
                            j,
                            i,
                            "N/A"
                            if np.isnan(value)
                            else f"{value:.3f}"
                            if metric == "rp_delta"
                            else f"{value:.2f}",
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="white"
                            if np.isfinite(value)
                            and metric != "rp_delta"
                            and value < 0.65
                            else "black",
                        )
                fig.colorbar(im, ax=ax, shrink=0.8)
        fig.suptitle(
            "18-second flights | 16 paired seeds/cell\n"
            + (
                "Tracking: only pairs without ground crossing; gray means none"
                if filename.startswith("tracking")
                else "All trials; ground and tracking flags may overlap"
            )
        )
        fig.savefig(out / filename, dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for col, amplitude in enumerate([0.4, 0.8]):
        for strength in [0.8, 1.0, 1.2, 1.6]:
            cells = [
                r
                for r in grid
                if r["amplitude"] == amplitude and r["strength"] == strength
            ]
            for row, metric in enumerate(
                ["after_active_yaw_rms", "after_tail_yaw_rms"]
            ):
                axes[row, col].plot(
                    [r["dwell"] for r in cells],
                    [r[metric] for r in cells],
                    "o-",
                    label=f"{strength:g}x motors",
                )
        for row in range(2):
            axes[row, col].set(
                title=f"Yaw amplitude ±{amplitude:g} rad/s",
                xlabel="Dwell (seconds)",
                ylabel=("Active-window" if row == 0 else "Final-quarter")
                + " yaw RMS (rad/s)",
            )
            axes[row, col].set_xticks([1, 2, 4, 8])
            axes[row, col].legend()
            axes[row, col].grid(alpha=0.2)
    fig.suptitle(
        "After mixer fix | means of 16 paired seeds per cell\n0.65x omitted: every flight crossed ground"
    )
    fig.savefig(out / "dwell_response.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
