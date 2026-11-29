"""Report paired experimental outcomes without treating grid cells as independent."""

import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return center - half, center + half


def report(out):
    out = Path(out)
    meta = json.loads((out / "metadata.json").read_text())
    with (out / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    gains, strengths = np.array(meta["gains"]), np.array(meta["strengths"])
    n = meta["trials_per_cell"]
    grids, summaries, pairs, grid_rows = {}, {}, [], []
    for profile in meta["profiles"]:
        selected = [r for r in rows if r["profile"] == profile]
        records = {}
        for variant in ["before", "after"]:
            data = [r for r in selected if r["mixer"] == variant]
            records[variant] = {
                (r["gain_scale"], r["thrust_scale"], r["trial"]): r for r in data
            }
            count = (
                np.array([r["failed"] == "True" for r in data])
                .reshape(len(gains), len(strengths), n)
                .sum(axis=2)
            )
            grids[profile, variant] = count / n
            lo, hi = wilson(count, n)
            for i, gain in enumerate(gains):
                for j, strength in enumerate(strengths):
                    grid_rows.append(
                        [
                            profile,
                            variant,
                            gain,
                            strength,
                            int(count[i, j]),
                            n,
                            count[i, j] / n,
                            lo[i, j],
                            hi[i, j],
                        ]
                    )
        saved = harmed = 0
        tracking_deltas = []
        for key, b in records["before"].items():
            a = records["after"][key]
            assert a["noise_seed"] == b["noise_seed"]
            saved += b["failed"] == "True" and a["failed"] == "False"
            harmed += b["failed"] == "False" and a["failed"] == "True"
            complete = b["ground"] == "False" and a["ground"] == "False"
            rp_delta = float(a["rp_rms"]) - float(b["rp_rms"])
            if complete:
                tracking_deltas.append(rp_delta)
            pairs.append(
                [
                    profile,
                    *key,
                    b["failed"],
                    a["failed"],
                    complete,
                    rp_delta,
                    float(a["rate_rms"]) - float(b["rate_rms"]),
                    float(a["motor_saturation_fraction"])
                    - float(b["motor_saturation_fraction"]),
                ]
            )
        summaries[profile] = dict(
            pairs=len(records["before"]),
            before_failures=sum(
                r["failed"] == "True" for r in records["before"].values()
            ),
            after_failures=sum(
                r["failed"] == "True" for r in records["after"].values()
            ),
            fail_to_pass=int(saved),
            pass_to_fail=int(harmed),
            both_airborne_pairs=len(tracking_deltas),
            mean_rp_rms_delta_both_airborne=float(np.mean(tracking_deltas))
            if tracking_deltas
            else None,
        )
    with (out / "grid.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "profile",
                "mixer",
                "gain_scale",
                "thrust_scale",
                "failures",
                "trials",
                "failure_rate",
                "wilson95_low",
                "wilson95_high",
            ]
        )
        w.writerows(grid_rows)
    with (out / "paired.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "profile",
                "gain_scale",
                "thrust_scale",
                "trial",
                "before_failed",
                "after_failed",
                "both_airborne",
                "rp_rms_delta",
                "rate_rms_delta",
                "saturation_delta",
            ]
        )
        w.writerows(pairs)
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for row, profile in enumerate(meta["profiles"]):
        for col, variant in enumerate(["before", "after"]):
            ax = axes[row, col]
            rates = grids[profile, variant].T
            im = ax.pcolormesh(
                gains, strengths, rates, shading="nearest", vmin=0, vmax=1, cmap="magma"
            )
            if rates.min() < 0.5 < rates.max():
                cs = ax.contour(gains, strengths, rates, levels=[0.5], colors="cyan")
                ax.clabel(cs, fmt={0.5: "50%"})
            ax.set(
                title=f"{profile}: {variant}",
                xlabel="PID multiplier",
                ylabel="Motor strength multiplier",
            )
            fig.colorbar(im, ax=ax, label="Failure rate")
        delta = (grids[profile, "after"] - grids[profile, "before"]).T
        ax = axes[row, 2]
        im = ax.pcolormesh(
            gains, strengths, delta, shading="nearest", vmin=-1, vmax=1, cmap="RdBu_r"
        )
        ax.set(
            title=f"{profile}: after − before",
            xlabel="PID multiplier",
            ylabel="Motor strength multiplier",
        )
        fig.colorbar(im, ax=ax, label="Failure-rate change (negative improves)")
    fig.suptitle(f"Native Elodin SDK | paired trials | {n} seeds per cell", fontsize=16)
    fig.savefig(out / "failure_maps.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    j = int(np.argmin(abs(strengths - 1)))
    for ax, profile in zip(axes, meta["profiles"]):
        for variant in ["before", "after"]:
            y = grids[profile, variant][:, j]
            lo, hi = wilson(y * n, n)
            ax.plot(gains, y, "o-", label=variant)
            ax.fill_between(gains, lo, hi, alpha=0.12)
        ax.set(
            title=f"{profile}: motor strength {strengths[j]:g}x",
            xlabel="PID multiplier",
            ylabel="Failure rate",
            ylim=(-0.03, 1.03),
        )
        ax.legend()
        ax.grid(alpha=0.2)
    fig.suptitle("Nominal motor-strength slices | pointwise 95% Wilson intervals")
    fig.savefig(out / "gain_slices.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, profile in zip(axes, meta["profiles"]):
        data = [p for p in pairs if p[0] == profile and p[6]]
        values = [p[7] for p in data]
        ax.hist(values, bins=30, color="#236c8b")
        ax.axvline(0, color="black", linestyle="--")
        ax.set(
            title=f"{profile}: {len(values)} pairs without ground crossing",
            xlabel="Roll/pitch RMS after − before (rad/s)",
            ylabel="Trial pairs",
        )
    fig.suptitle("Tracking changes on paired airborne flights; negative improves")
    fig.savefig(out / "tracking_changes.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
