"""Independent saved-data audit and comparison, without the Elodin SDK."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from yaw_tuning_analysis import write_csv


def read(path):
    records = list(csv.DictReader(path.open()))
    text_fields = {"case", "rpm_noise", "motor_start", "mixer"}
    for r in records:
        for k, v in list(r.items()):
            if k not in text_fields:
                r[k] = v == "True" if v in {"True", "False"} else float(v)
    return records


def audit_part(path):
    path = Path(path)
    meta = json.loads((path / "metadata.json").read_text())
    assert meta["startup_gain"] == 4 and meta["yaw_lead"] == 1.2
    assert meta["seed"] == 20261208 and meta["seed_indices"] == 64
    assert meta["strength"] in [0.8, 1.0, 1.2]
    for name, digest in meta["hashes"].items():
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == digest
    for name, digest in meta["source_sha256"].items():
        raw = subprocess.check_output(["git", "show", meta["code_commit"] + ":" + name])
        assert hashlib.sha256(raw).hexdigest() == digest, name
    data = np.load(path / "inputs.npz")
    seeds = set(data["noise_seed"])
    assert len(seeds) == 64
    for old in [
        "results/altitude-robustness/inputs.npz",
        "results/recovery/development_inputs.npz",
        "results/recovery/evaluation_inputs.npz",
    ]:
        assert not seeds.intersection(np.load(old)["noise_seed"])
    rows = read(path / "flights.csv")
    assert len(rows) == meta["flights"] == 1536
    expected = {
        (n, s, d, m, i)
        for n in ["exact", "moderate", "stress"]
        for s in ["stopped", "hover"]
        for d in [-1, 1]
        for m in ["before", "after"]
        for i in range(64)
    }
    actual = {
        (r["rpm_noise"], r["motor_start"], r["sign"], r["mixer"], r["trial"])
        for r in rows
    }
    assert actual == expected
    assert len({r["case"] for r in rows}) == len(rows)
    for r in rows:
        assert r["strength"] == meta["strength"]
        assert r["noise_seed"] == int(data["noise_seed"][int(r["trial"])])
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
    traces = np.load(path / "traces.npz")
    assert len(traces.files) == 24
    for name in traces.files:
        trace = traces[name]
        r = next(r for r in rows if r["case"] == name)
        assert trace.shape == (894, 24) and np.isfinite(trace).all()
        np.testing.assert_allclose(trace[-1, 12], r["min_height"], atol=1e-12)
        np.testing.assert_allclose(
            abs(trace[-1, 7] - 10), r["final_height_error"], atol=1e-12
        )
        assert (trace[:, 8:12] >= 1152 - 1e-6).all() and (
            trace[:, 8:12] <= 1857.5 + 1e-6
        ).all()
    return rows, meta


def report(root):
    root = Path(root)
    rows, metas = [], []
    for strength in [0.8, 1.0, 1.2]:
        r, m = audit_part(root / f"strength-{strength:g}")
        rows += r
        metas.append(m)
    assert len({m["code_commit"] for m in metas}) == 1
    assert len({m["hashes"]["inputs.npz"] for m in metas}) == 1
    write_csv(root / "flights.csv", rows)
    cells, paired = [], []
    for strength in [0.8, 1.0, 1.2]:
        for start in ["stopped", "hover"]:
            for noise in ["exact", "moderate", "stress"]:
                for mixer in ["before", "after"]:
                    group = [
                        r
                        for r in rows
                        if (r["strength"], r["motor_start"], r["rpm_noise"], r["mixer"])
                        == (strength, start, noise, mixer)
                    ]
                    cells.append(
                        dict(
                            strength=strength,
                            motor_start=start,
                            rpm_noise=noise,
                            mixer=mixer,
                            flights=len(group),
                            passed=sum(r["passed"] for r in group),
                            altitude_passed=sum(r["altitude_passed"] for r in group),
                            height_band_passed=sum(
                                r["min_height"] >= 9.5 and r["max_height"] <= 10.5
                                for r in group
                            ),
                            settled=sum(
                                r["final_second_height_error"] <= 0.1
                                and r["final_second_vertical_speed"] <= 0.1
                                for r in group
                            ),
                            yaw_passed=sum(r["yaw_passed"] for r in group),
                            ground=sum(r["ground"] for r in group),
                            lowest_height=min(r["min_height"] for r in group),
                            highest_height=max(r["max_height"] for r in group),
                            worst_overshoot=max(r["overshoot_deg"] for r in group),
                            worst_final_height_error=max(
                                r["final_height_error"] for r in group
                            ),
                        )
                    )
    by_key = {
        (
            r["strength"],
            r["motor_start"],
            r["rpm_noise"],
            r["mixer"],
            r["sign"],
            r["trial"],
        ): r
        for r in rows
    }
    for r in rows:
        for comparison, noise, mixer in [
            ("mixer", r["rpm_noise"], "before"),
            ("noise", "exact", r["mixer"]),
        ]:
            if (comparison == "mixer" and r["mixer"] == "before") or (
                comparison == "noise" and r["rpm_noise"] == "exact"
            ):
                continue
            b = by_key[
                (r["strength"], r["motor_start"], noise, mixer, r["sign"], r["trial"])
            ]
            assert r["noise_seed"] == b["noise_seed"]
            paired.append(
                dict(
                    comparison=comparison,
                    case=r["case"],
                    reference=b["case"],
                    saved=not b["passed"] and r["passed"],
                    harmed=b["passed"] and not r["passed"],
                    height_error_delta=r["peak_height_error"] - b["peak_height_error"],
                    overshoot_delta=r["overshoot_deg"] - b["overshoot_deg"],
                )
            )
    write_csv(root / "cells.csv", cells)
    write_csv(root / "paired.csv", paired)
    summary = dict(
        flights=len(rows),
        cells=cells,
        comparisons={
            c: dict(
                pairs=sum(r["comparison"] == c for r in paired),
                saved=sum(r["saved"] for r in paired if r["comparison"] == c),
                harmed=sum(r["harmed"] for r in paired if r["comparison"] == c),
            )
            for c in ["mixer", "noise"]
        },
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for col, start in enumerate(["stopped", "hover"]):
        for noise, color in zip(
            ["exact", "moderate", "stress"], ["#444444", "#1477ba", "#d96b20"]
        ):
            for mixer, style in [("before", "--"), ("after", "-")]:
                group = [
                    r
                    for r in cells
                    if r["motor_start"] == start
                    and r["rpm_noise"] == noise
                    and r["mixer"] == mixer
                ]
                x = [r["strength"] for r in group]
                label = f"{noise}, {'original' if mixer == 'before' else 'fixed'} mixer"
                axes[0, col].plot(
                    x,
                    [
                        max(10 - r["lowest_height"], r["highest_height"] - 10)
                        for r in group
                    ],
                    style,
                    marker="o",
                    color=color,
                    label=label,
                )
                axes[1, col].plot(
                    x,
                    [r["passed"] for r in group],
                    style,
                    marker="o",
                    color=color,
                    label=label,
                )
        axes[0, col].axhline(
            0.5, color="red", alpha=0.5, label="0.5 m allowed deviation"
        )
        axes[0, col].set(
            title=f"{start} motors: worst height deviation",
            ylabel="Distance from 10 m (m)",
        )
        axes[1, col].set(
            title=f"{start} motors: complete passes",
            ylabel="Passes / 128",
            ylim=(-3, 132),
        )
        for ax in axes[:, col]:
            ax.set_xlabel("Actual motor strength / nominal")
            ax.set_xticks([0.8, 1, 1.2])
            ax.grid(alpha=0.2)
        axes[0, col].legend(fontsize=8)
    fig.suptitle(
        "Frozen recovery + yaw lead: 64 fresh paired seeds, both turn directions"
    )
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    print("AUDIT PASSED", json.dumps(summary["comparisons"]))
    print(json.dumps(cells, indent=2))


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
