"""Audit saved adaptive-controller experiments without importing the SDK."""

import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np
from yaw_tuning_analysis import write_csv


def comparisons(rows, kind):
    field, old, new = (
        ("strategy", "baseline", "adaptive")
        if kind == "controller"
        else ("mixer", "before", "after")
    )
    keys = [
        "strength",
        "rpm_noise",
        "motor_start",
        "sign",
        "trial",
        "strategy",
        "mixer",
    ]
    keys.remove(field)
    reference = {tuple(r[k] for k in keys): r for r in rows if r[field] == old}
    pairs = []
    for r in rows:
        if r[field] != new:
            continue
        b = reference[tuple(r[k] for k in keys)]
        assert b["noise_seed"] == r["noise_seed"]
        pairs.append(
            dict(
                case=r["case"],
                reference=b["case"],
                saved=not b["passed"] and r["passed"],
                harmed=b["passed"] and not r["passed"],
            )
        )
    assert len(pairs) == len(reference) == len(rows) // 2
    return dict(
        pairs=len(pairs),
        saved=sum(p["saved"] for p in pairs),
        harmed=sum(p["harmed"] for p in pairs),
    )


def audit_part(path):
    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text())
    n, seed = (8, 20261209) if meta["stage"] == "development" else (64, 20261210)
    assert meta["seed_indices"] == n and meta["seed"] == seed
    assert meta["settings"] == dict(
        startup_gain=4.0,
        yaw_lead=1.2,
        observer_window_ticks=75,
        observer_blend=0.5,
        observer_bounds=[0.6, 1.4],
    )
    for name, digest in meta["hashes"].items():
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == digest
    for name, digest in meta["source_sha256"].items():
        raw = subprocess.check_output(["git", "show", meta["code_commit"] + ":" + name])
        assert hashlib.sha256(raw).hexdigest() == digest, name
    inputs = np.load(path / "inputs.npz")
    seeds = set(inputs["noise_seed"])
    assert len(seeds) == n
    for old in [
        "results/altitude-robustness/inputs.npz",
        "results/recovery/development_inputs.npz",
        "results/recovery/evaluation_inputs.npz",
        "results/rpm-strength/strength-1/inputs.npz",
    ]:
        assert not seeds.intersection(np.load(old)["noise_seed"])
    rows = json.loads((path / "flights.json").read_text())
    assert len(rows) == meta["flights"] == n * 48
    fields = ["strategy", "rpm_noise", "motor_start", "sign", "mixer", "trial"]
    expected = set(
        itertools.product(
            ["baseline", "adaptive"],
            ["exact", "moderate", "stress"],
            ["stopped", "hover"],
            [-1, 1],
            ["before", "after"],
            range(n),
        )
    )
    assert {tuple(r[k] for k in fields) for r in rows} == expected
    by_name = {r["case"]: r for r in rows}
    assert len(by_name) == len(rows)
    for r in rows:
        assert r["strength"] == meta["strength"] and r["stage"] == meta["stage"]
        assert r["noise_seed"] == int(inputs["noise_seed"][r["trial"]])
        assert all(np.isfinite(v) for v in r.values() if isinstance(v, (float, int)))
        band = r["min_height"] >= 9.5 and r["max_height"] <= 10.5
        settled = (
            r["final_second_height_error"] <= 0.1
            and r["final_second_vertical_speed"] <= 0.1
        )
        assert r["altitude_passed"] == (band and settled and not r["ground"])
        assert r["passed"] == (
            r["altitude_passed"] and r["yaw_passed"] and not r["ground"]
        )
        if r["strategy"] == "adaptive":
            assert (
                0.6
                <= r["min_estimate"]
                <= r["final_estimate"]
                <= r["max_estimate"]
                <= 1.4
            )
    traces = np.load(path / "traces.npz")
    assert len(traces.files) == (48 if n == 64 else 0)
    for name in traces.files:
        r, t = by_name[name], traces[name]
        assert t.shape == (894, 29 if r["strategy"] == "adaptive" else 24)
        assert np.isfinite(t).all()
        np.testing.assert_allclose(t[-1, 12], r["min_height"], atol=1e-12)
        np.testing.assert_allclose(
            abs(t[-1, 7] - 10), r["final_height_error"], atol=1e-12
        )
        assert (t[:, 8:12] >= 1152 - 1e-6).all() and (t[:, 8:12] <= 1857.5 + 1e-6).all()
    return rows, meta


def report(root):
    root = Path(root)
    stages, metas = {}, []
    for stage in ["development", "evaluation"]:
        rows = []
        for strength in [0.8, 1.0, 1.2]:
            part, meta = audit_part(root / stage / f"strength-{strength:g}")
            rows += part
            metas.append(meta)
        stages[stage] = rows
        assert (
            len({m["hashes"]["inputs.npz"] for m in metas if m["stage"] == stage}) == 1
        )
    assert len({m["code_commit"] for m in metas}) == 1
    assert not {r["noise_seed"] for r in stages["development"]}.intersection(
        r["noise_seed"] for r in stages["evaluation"]
    )
    rows = stages["evaluation"]
    cells = []
    for strength, strategy, noise, start, mixer in itertools.product(
        [0.8, 1.0, 1.2],
        ["baseline", "adaptive"],
        ["exact", "moderate", "stress"],
        ["stopped", "hover"],
        ["before", "after"],
    ):
        keys = dict(
            strength=strength,
            strategy=strategy,
            rpm_noise=noise,
            motor_start=start,
            mixer=mixer,
        )
        g = [r for r in rows if all(r[k] == v for k, v in keys.items())]
        cells.append(
            dict(
                **keys,
                flights=len(g),
                passed=sum(r["passed"] for r in g),
                height_band_passed=sum(
                    r["min_height"] >= 9.5 and r["max_height"] <= 10.5 for r in g
                ),
                yaw_passed=sum(r["yaw_passed"] for r in g),
                lowest_height=min(r["min_height"] for r in g),
                highest_height=max(r["max_height"] for r in g),
                worst_final_error=max(r["final_second_height_error"] for r in g),
            )
        )
    write_csv(root / "cells.csv", cells)
    summary = dict(
        flights=len(rows),
        development_flights=len(stages["development"]),
        comparisons={kind: comparisons(rows, kind) for kind in ["controller", "mixer"]},
        cells=cells,
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, start in zip(axes, ["stopped", "hover"]):
        for strategy, color in [("baseline", "#b35422"), ("adaptive", "#1477ba")]:
            for mixer, style in [("before", "--"), ("after", "-")]:
                g = [
                    r
                    for r in cells
                    if r["strategy"] == strategy
                    and r["motor_start"] == start
                    and r["mixer"] == mixer
                    and r["rpm_noise"] == "stress"
                ]
                ax.plot(
                    [r["strength"] for r in g],
                    [max(10 - r["lowest_height"], r["highest_height"] - 10) for r in g],
                    style,
                    marker="o",
                    color=color,
                    label=f"{strategy}, {mixer} mixer",
                )
        ax.axhline(0.5, color="red", alpha=0.5, label="Allowed deviation")
        ax.set(
            title=f"{start} motors",
            xlabel="Actual motor strength / nominal",
            ylabel="Worst distance from 10 m (m)",
            xticks=[0.8, 1.0, 1.2],
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Noisy RPM (stress): 64 fresh paired seeds, both turn directions")
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    print("AUDIT PASSED", json.dumps(summary["comparisons"]))


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
