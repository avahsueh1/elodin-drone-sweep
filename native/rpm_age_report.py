"""Audit frozen selection and paired RPM-age evaluation without the native SDK."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from rpm_transport_report import PROFILES, aggregate, band, settled
from yaw_tuning_analysis import write_csv

POLICIES = ["baseline", "age10", "age30", "age100"]


def key(r):
    return tuple(
        r[k] for k in ["profile", "strength", "motor_start", "sign", "mixer", "trial"]
    )


def report():
    root = Path("results/rpm-age")
    selection = json.loads((root / "selected.json").read_text())
    selected = selection["policy"]
    selection_hash = hashlib.sha256((root / "selected.json").read_bytes()).hexdigest()
    stages, inputs = {}, {}
    for stage, n, seed in [("development", 12, 20261215), ("evaluation", 64, 20261216)]:
        policies = POLICIES if stage == "development" else ["baseline", selected]
        rows = []
        for profile, strength in itertools.product(PROFILES, [0.8, 1.0, 1.2]):
            folder = root / stage / profile / f"strength-{strength:g}"
            meta = json.loads((folder / "metadata.json").read_text())
            assert (
                meta["stage"] == stage
                and meta["profile"] == profile
                and meta["strength"] == strength
            )
            assert (
                meta["seed"] == seed and meta["n"] == n and meta["policies"] == policies
            )
            assert (
                meta["rpm_noise"] == "stress"
                and meta["transport_parameters"] == PROFILES[profile]
            )
            assert meta["code_commit"] == selection["code_commit"]
            assert meta["selection_sha256"] == (
                None if stage == "development" else selection_hash
            )
            for name, digest in meta["hashes"].items():
                assert (
                    hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
                )
            data = dict(np.load(folder / "inputs.npz"))
            if stage not in inputs:
                inputs[stage] = data
            for name, value in data.items():
                np.testing.assert_array_equal(value, inputs[stage][name])
            records = json.loads((folder / "flights.json").read_text())
            fields = ["policy", "motor_start", "sign", "mixer", "trial"]
            expected = set(
                itertools.product(
                    policies,
                    ["stopped", "hover"],
                    [-1, 1],
                    ["before", "after"],
                    range(n),
                )
            )
            assert (
                len(records) == len(expected)
                and {tuple(r[k] for k in fields) for r in records} == expected
            )
            lookup = {r["case"]: r for r in records}
            assert len(lookup) == len(records)
            for r in records:
                assert (
                    r["stage"] == stage
                    and r["profile"] == profile
                    and r["strength"] == strength
                )
                assert r["rpm_noise"] == "stress" and r["noise_seed"] == int(
                    data["noise_seed"][r["trial"]]
                )
                assert all(
                    np.isfinite(v) for v in r.values() if isinstance(v, (int, float))
                )
                assert r["altitude_passed"] == (
                    band(r) and settled(r) and not r["ground"]
                )
                assert r["passed"] == (
                    r["altitude_passed"] and r["yaw_passed"] and not r["ground"]
                )
                delay, loss, burst = PROFILES[profile]
                if burst:
                    ticks = np.arange(r["total_packets"])
                    assert r["lost_packets"] == np.sum(
                        (ticks % 300 >= 30) & (ticks % 300 < 90)
                    )
                elif loss == 0:
                    assert r["lost_packets"] == 0
                else:
                    assert 0.15 < r["lost_packets"] / r["total_packets"] < 0.25
                if loss == 0:
                    np.testing.assert_allclose(
                        r["max_rpm_age"], delay / 300 + 0.2 * burst
                    )
            traces = np.load(folder / "traces.npz")
            for name in traces.files:
                t, r = traces[name], lookup[name]
                assert t.shape[1] == (37 if r["policy"] == "baseline" else 41)
                assert np.isfinite(t).all()
                np.testing.assert_allclose(t[-1, 12], r["min_height"], atol=1e-10)
                np.testing.assert_allclose(
                    max(10, t[:, 7].max()), r["max_height"], atol=1e-10
                )
                assert (
                    t[-1, 34] == r["lost_packets"] and t[-1, 36] == r["total_packets"]
                )
                if profile == "immediate" and r["policy"] != "baseline":
                    np.testing.assert_array_equal(t[:, 37:41], t[:, 29:33])
            rows += records
        stages[stage] = rows
        seeds = set(inputs[stage]["noise_seed"])
        assert len(seeds) == n
        for old in Path("results").glob("**/*inputs.npz"):
            if "rpm-age" not in str(old):
                old_data = np.load(old)
                if "noise_seed" in old_data:
                    assert not seeds.intersection(old_data["noise_seed"].ravel()), old
    assert not set(inputs["development"]["noise_seed"]).intersection(
        inputs["evaluation"]["noise_seed"]
    )
    baseline = {key(r): r for r in stages["development"] if r["policy"] == "baseline"}
    candidates = []
    for policy in POLICIES:
        group = [r for r in stages["development"] if r["policy"] == policy]
        harmed = sum(baseline[key(r)]["passed"] and not r["passed"] for r in group)
        failures = sum(not r["passed"] for r in group)
        candidates.append(
            {
                "policy": policy,
                "failures": failures,
                "new_failures": harmed,
                "objective": failures + 2 * harmed,
                "worst_height_error": max(r["peak_height_error"] for r in group),
            }
        )
    assert candidates == selection["candidates"]
    best = min(
        candidates,
        key=lambda r: (
            r["objective"],
            r["worst_height_error"],
            POLICIES.index(r["policy"]),
        ),
    )
    assert best["policy"] == selected and best["failures"] < candidates[0]["failures"]
    rows = stages["evaluation"]
    baseline = {key(r): r for r in rows if r["policy"] == "baseline"}
    new = [r for r in rows if r["policy"] == selected]
    # Fresh feedback must preserve the original flight, not just the pass flag.
    for r in new:
        if r["profile"] == "immediate":
            old = baseline[key(r)]
            for field in [
                "min_height",
                "max_height",
                "final_second_height_error",
                "final_second_vertical_speed",
                "overshoot_deg",
            ]:
                np.testing.assert_allclose(r[field], old[field], atol=1e-9, rtol=1e-9)
    cells = []
    fields = ["policy", "profile", "strength", "mixer"]
    for values in itertools.product(
        ["baseline", selected], PROFILES, [0.8, 1.0, 1.2], ["before", "after"]
    ):
        group = [r for r in rows if tuple(r[k] for k in fields) == values]
        cells.append({**dict(zip(fields, values)), **aggregate(group)})
    profiles = []
    for policy, profile in itertools.product(["baseline", selected], PROFILES):
        group = [r for r in rows if r["policy"] == policy and r["profile"] == profile]
        profiles.append({"policy": policy, "profile": profile, **aggregate(group)})
    originals = {
        (r["profile"], r["strength"], r["motor_start"], r["sign"], r["trial"]): r
        for r in new
        if r["mixer"] == "before"
    }
    changes = sum(
        r["passed"]
        != originals[
            (r["profile"], r["strength"], r["motor_start"], r["sign"], r["trial"])
        ]["passed"]
        for r in new
        if r["mixer"] == "after"
    )
    summary = {
        "audit_passed": True,
        "policy": selected,
        "code_commit": selection["code_commit"],
        "selection_sha256": selection_hash,
        "development_flights": len(stages["development"]),
        "evaluation_flights": len(rows),
        "baseline": aggregate(list(baseline.values())),
        "selected": aggregate(new),
        "saved": sum(not baseline[key(r)]["passed"] and r["passed"] for r in new),
        "new_failures": sum(
            baseline[key(r)]["passed"] and not r["passed"] for r in new
        ),
        "mixer_outcome_changes": changes,
        "profiles": profiles,
        "cells": cells,
    }
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", newline="\n"
    )
    write_csv(root / "cells.csv", cells)
    write_csv(root / "profiles.csv", profiles)
    write_csv(root / "remaining-failures.csv", [r for r in new if not r["passed"]])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 3, figsize=(14, 5), sharey=True, constrained_layout=True
    )
    for ax, strength in zip(axes, [0.8, 1.0, 1.2]):
        ax.axhspan(9.5, 10.5, color="#55a878", alpha=0.12)
        for policy, color, offset in [
            ("baseline", "#c45c25", -0.14),
            (selected, "#1678b6", 0.14),
        ]:
            for mixer, extra, marker in [
                ("before", -0.035, "_"),
                ("after", 0.035, "o"),
            ]:
                for i, profile in enumerate(PROFILES):
                    cell = next(
                        r
                        for r in cells
                        if r["policy"] == policy
                        and r["profile"] == profile
                        and r["strength"] == strength
                        and r["mixer"] == mixer
                    )
                    ax.plot(
                        [i + offset + extra] * 2,
                        [cell["min_height"], cell["max_height"]],
                        color=color,
                        marker=marker,
                        markersize=3,
                        linewidth=1.5,
                        label=f"{policy}, {mixer}" if i == 0 else None,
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
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("Full-flight height range (m)")
    fig.suptitle(
        "RPM age compensation: frozen selection, 64 fresh paired seeds, both starts/directions"
    )
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    print(
        "AUDIT PASSED",
        json.dumps(
            {k: v for k, v in summary.items() if k not in ["cells", "profiles"]},
            indent=2,
        ),
    )


if __name__ == "__main__":
    report()
