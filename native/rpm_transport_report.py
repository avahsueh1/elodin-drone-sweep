"""Audit and summarize the frozen RPM transport campaign without the SDK."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from yaw_tuning_analysis import write_csv

PROFILES = {
    "immediate": [0, 0.0, False],
    "delay30": [9, 0.0, False],
    "delay100": [30, 0.0, False],
    "loss20": [0, 0.2, False],
    "burst200": [0, 0.0, True],
    "delay100_burst200": [30, 0.0, True],
}


def band(r):
    return r["min_height"] >= 9.5 and r["max_height"] <= 10.5


def settled(r):
    return (
        r["final_second_height_error"] <= 0.1
        and r["final_second_vertical_speed"] <= 0.1
    )


def key(r):
    return tuple(r[k] for k in ["strength", "motor_start", "sign", "mixer", "trial"])


def aggregate(rows):
    return {
        "flights": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "band_passed": sum(band(r) for r in rows),
        "settled": sum(settled(r) for r in rows),
        "yaw_passed": sum(r["yaw_passed"] for r in rows),
        "ground_crossings": sum(r["ground"] for r in rows),
        "min_height": min(r["min_height"] for r in rows),
        "max_height": max(r["max_height"] for r in rows),
        "max_rpm_age": max(r["max_rpm_age"] for r in rows),
        "min_loss_fraction": min(r["lost_packets"] / r["total_packets"] for r in rows),
        "max_loss_fraction": max(r["lost_packets"] / r["total_packets"] for r in rows),
    }


def report():
    root = Path("results/rpm-transport")
    rows, commits, reference = [], set(), None
    for profile, parameters in PROFILES.items():
        for strength in [0.8, 1.0, 1.2]:
            folder = root / profile / f"strength-{strength:g}"
            meta = json.loads((folder / "metadata.json").read_text())
            assert (
                meta["profile"],
                meta["strength"],
                meta["seed"],
                meta["n"],
                meta["gains"],
                meta["rpm_noise"],
                meta["transport_parameters"],
            ) == (profile, strength, 20261214, 64, [8.0], "stress", parameters)
            commits.add(meta["code_commit"])
            for name, digest in meta["hashes"].items():
                assert (
                    hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
                )
            data = dict(np.load(folder / "inputs.npz"))
            if reference is None:
                reference = data
            for name, value in data.items():
                np.testing.assert_array_equal(value, reference[name])
            records = json.loads((folder / "flights.json").read_text())
            expected = set(
                itertools.product(
                    ["stopped", "hover"], [-1, 1], ["before", "after"], range(64)
                )
            )
            assert len(records) == len(expected) == 512
            assert {
                tuple(r[k] for k in ["motor_start", "sign", "mixer", "trial"])
                for r in records
            } == expected
            lookup = {r["case"]: r for r in records}
            assert len(lookup) == 512
            for r in records:
                assert r["strength"] == strength and r["profile"] == profile
                assert r["gain"] == 8 and r["rpm_noise"] == "stress"
                assert r["noise_seed"] == int(data["noise_seed"][r["trial"]])
                assert all(
                    np.isfinite(v) for v in r.values() if isinstance(v, (int, float))
                )
                assert r["altitude_passed"] == (
                    band(r) and settled(r) and not r["ground"]
                )
                assert r["passed"] == (
                    r["altitude_passed"] and r["yaw_passed"] and not r["ground"]
                )
                ticks = np.arange(r["total_packets"])
                if parameters[2]:
                    assert r["lost_packets"] == np.sum(
                        (ticks % 300 >= 30) & (ticks % 300 < 90)
                    )
                elif not parameters[1]:
                    assert r["lost_packets"] == 0
                else:
                    assert 0.15 < r["lost_packets"] / len(ticks) < 0.25
                if not parameters[1]:
                    np.testing.assert_allclose(
                        r["max_rpm_age"], parameters[0] / 300 + 0.2 * parameters[2]
                    )
            traces = np.load(folder / "traces.npz")
            for name in traces.files:
                t, r = traces[name], lookup[name]
                assert t.shape[1] == 37 and np.isfinite(t).all()
                np.testing.assert_allclose(t[-1, 12], r["min_height"], atol=1e-10)
                np.testing.assert_allclose(
                    max(10, t[:, 7].max()), r["max_height"], atol=1e-10
                )
                assert (
                    t[-1, 34] == r["lost_packets"] and t[-1, 36] == r["total_packets"]
                )
                assert t[:, 33].max() <= r["max_rpm_age"] + 1e-10
                if parameters[2]:
                    phase = (t[:, 36].astype(int) - 1) % 300
                    np.testing.assert_array_equal(
                        t[:, 35], (phase >= 30) & (phase < 90)
                    )
            rows += records
    assert len(commits) == 1
    seeds = set(reference["noise_seed"])
    assert len(seeds) == 64
    for old in Path("results").glob("**/*inputs.npz"):
        if "rpm-transport" not in str(old):
            previous = np.load(old)
            if "noise_seed" in previous:
                assert not seeds.intersection(previous["noise_seed"].ravel()), old
    baseline = {key(r): r for r in rows if r["profile"] == "immediate"}
    profiles = []
    for profile in PROFILES:
        group = [r for r in rows if r["profile"] == profile]
        profiles.append(
            {
                "profile": profile,
                **aggregate(group),
                "new_failures": sum(
                    baseline[key(r)]["passed"] and not r["passed"] for r in group
                ),
                "rescued": sum(
                    not baseline[key(r)]["passed"] and r["passed"] for r in group
                ),
            }
        )
    cells = []
    fields = ["profile", "strength", "mixer", "motor_start"]
    for values in itertools.product(
        PROFILES, [0.8, 1.0, 1.2], ["before", "after"], ["stopped", "hover"]
    ):
        group = [r for r in rows if tuple(r[k] for k in fields) == values]
        cells.append({**dict(zip(fields, values)), **aggregate(group)})
    originals = {
        (r["profile"], *key(r)[:3], r["trial"]): r
        for r in rows
        if r["mixer"] == "before"
    }
    changed = sum(
        r["passed"] != originals[(r["profile"], *key(r)[:3], r["trial"])]["passed"]
        for r in rows
        if r["mixer"] == "after"
    )
    summary = {
        "audit_passed": True,
        "code_commit": commits.pop(),
        "flights": len(rows),
        "mixer_outcome_changes": changed,
        "profiles": profiles,
        "cells": cells,
    }
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", newline="\n"
    )
    write_csv(root / "cells.csv", cells)
    write_csv(root / "profiles.csv", profiles)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 3, figsize=(14, 5), sharey=True, constrained_layout=True
    )
    for ax, strength in zip(axes, [0.8, 1.0, 1.2]):
        ax.axhspan(9.5, 10.5, color="#55a878", alpha=0.12)
        for mixer, color, offset in [
            ("before", "#c45c25", -0.10),
            ("after", "#1678b6", 0.10),
        ]:
            for i, profile in enumerate(PROFILES):
                g = [
                    r
                    for r in rows
                    if r["strength"] == strength
                    and r["mixer"] == mixer
                    and r["profile"] == profile
                ]
                low, high = (
                    min(r["min_height"] for r in g),
                    max(r["max_height"] for r in g),
                )
                ax.plot(
                    [i + offset] * 2,
                    [low, high],
                    color=color,
                    marker="_",
                    linewidth=2,
                    label=mixer + " mixer" if i == 0 else None,
                )
        ax.set(
            title=f"{strength:g}x motor strength",
            xticks=range(6),
            xticklabels=[
                "Immediate",
                "30 ms",
                "100 ms",
                "20% loss",
                "200 ms\noutage",
                "100 ms +\noutage",
            ],
        )
        ax.tick_params(axis="x", labelrotation=45, labelsize=8)
        ax.axhline(10, color="gray", linestyle=":", linewidth=0.8)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Full-flight height range (m)")
    fig.suptitle(
        "Frozen controller: 64 fresh paired seeds, stress RPM noise, both starts and turn directions"
    )
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    worst = max(rows, key=lambda r: r["max_height"])
    folder = root / worst["profile"] / f"strength-{worst['strength']:g}"
    trace = np.load(folder / "traces.npz")[worst["case"]]
    (root / "worst-case.json").write_text(
        json.dumps(worst, indent=2) + "\n", newline="\n"
    )
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), constrained_layout=True)
    axes[0].plot(trace[:, 0], trace[:, 7], color="#1678b6")
    axes[0].axhspan(9.5, 10.5, color="#55a878", alpha=0.15)
    axes[0].set(xlim=(0, 6), ylabel="Height (m)")
    axes[1].plot(
        trace[:, 0],
        np.sqrt(np.mean(trace[:, 20:24] ** 2, axis=1)),
        label="Actual RPM (end of tick)",
    )
    axes[1].plot(
        trace[:, 0],
        np.sqrt(np.mean(trace[:, 29:33] ** 2, axis=1)),
        label="RPM used by controller",
        linestyle="--",
    )
    axes[1].set(xlim=(0, 1.5), ylabel="Four-motor RMS RPM")
    axes[1].legend()
    axes[2].plot(trace[:, 0], trace[:, 17], label="Collective throttle (0-1)")
    axes[2].plot(trace[:, 0], trace[:, 33], label="Reading age (seconds)")
    axes[2].set(xlim=(0, 1.5), xlabel="Time (s)")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(
        "Worst peak-height case: 1.2x motors, stopped start, 100 ms delay + outages\nOriginal mixer; selected after evaluation for diagnosis"
    )
    fig.savefig(root / "worst-case.png", dpi=160)
    plt.close(fig)
    print(
        "AUDIT PASSED",
        json.dumps({k: v for k, v in summary.items() if k != "cells"}, indent=2),
    )


if __name__ == "__main__":
    report()
