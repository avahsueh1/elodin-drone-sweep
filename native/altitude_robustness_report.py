"""Audit paired robustness results and summarize all flights without the SDK."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from maneuver_plan import Plan, score
from yaw_tuning_analysis import write_csv


def report(out):
    out = Path(out)
    meta = json.loads((out / "metadata.json").read_text())
    rows = list(csv.DictReader((out / "flights.csv").open()))
    assert len(rows) == meta["flights"] == 388
    assert len({r["case"] for r in rows}) == 388
    for file, key in [
        ("inputs.npz", "inputs_sha256"),
        ("selected_traces.npz", "traces_sha256"),
    ]:
        assert hashlib.sha256((out / file).read_bytes()).hexdigest() == meta[key]
    for path, digest in meta["source_sha256"].items():
        assert (
            hashlib.sha256(
                subprocess.check_output(
                    ["git", "show", meta["code_commit"] + ":" + path]
                )
            ).hexdigest()
            == digest
        ), path
    inputs = np.load(out / "inputs.npz")
    assert len(set(inputs["noise_seed"])) == 32
    for previous in [
        "native/paired_inputs.npz",
        "mixer-followup/paired_inputs.npz",
        "yaw-envelope/paired_inputs.npz",
        "yaw-tuning/training_inputs.npz",
        "yaw-tuning/evaluation_inputs.npz",
        "yaw-tuning-v2/evaluation_inputs.npz",
        "yaw-shaping/evaluation_inputs.npz",
    ]:
        assert not set(inputs["noise_seed"]).intersection(
            np.load(Path("results") / previous)["noise_seed"]
        ), previous

    for r in rows:
        assert int(r["noise_seed"]) == inputs["noise_seed"][int(r["trial"])]
        for k, v in r.items():
            if k not in ["case", "condition", "mixer"] and v not in ["True", "False"]:
                assert np.isfinite(float(v)), (k, v)
        altitude = not any(
            r[k] == "True"
            for k in ["ground", "height_band_failed", "height_tail_failed"]
        )
        yaw = not any(
            r[k] == "True"
            for k in [
                "ground",
                "tilt_failed",
                "outbound_failed",
                "return_failed",
                "yaw_rate_failed",
            ]
        )
        assert altitude == (r["altitude_passed"] == "True")
        assert yaw == (r["yaw_passed"] == "True")
        assert (altitude and yaw) == (r["passed"] == "True")
        assert (r["height_band_failed"] == "True") == (
            float(r["min_height"]) < 9.5 or float(r["max_height"]) > 10.5
        )
        assert (r["height_tail_failed"] == "True") == (
            float(r["final_second_max_height_error"]) > 0.1
            or float(r["final_second_max_vertical_speed"]) > 0.1
        )
    pairs = []
    for b in [r for r in rows if r["mixer"] == "before"]:
        a = next(
            r
            for r in rows
            if r["mixer"] == "after"
            and all(r[k] == b[k] for k in ["sign", "condition", "trial"])
        )
        assert a["noise_seed"] == b["noise_seed"]
        pairs.append(
            dict(
                sign=b["sign"],
                condition=b["condition"],
                trial=b["trial"],
                before_passed=b["passed"],
                after_passed=a["passed"],
                saved=b["passed"] == "False" and a["passed"] == "True",
                harmed=b["passed"] == "True" and a["passed"] == "False",
                min_height_delta=float(a["min_height"]) - float(b["min_height"]),
                return_error_delta=float(a["return_error_deg"])
                - float(b["return_error_deg"]),
            )
        )
    assert len(pairs) == 194
    write_csv(out / "paired.csv", pairs)
    traces = np.load(out / "selected_traces.npz")
    for name in traces.files:
        r = next(r for r in rows if r["case"] == name)
        a = traces[name]
        p = meta["plans"][r["sign"]]
        plan = Plan(**{k: p[k] for k in Plan.__dataclass_fields__})
        assert a.shape == (8922, 20) and np.isfinite(a).all()
        np.testing.assert_allclose(
            a[:, 0], np.arange(1, len(a) + 1) / 300, atol=1e-8, rtol=0
        )
        assert score(plan, a[:, :16])["passed"] == (r["yaw_passed"] == "True")
        np.testing.assert_allclose(float(r["min_height"]), a[-1, 12], atol=1e-12)
        np.testing.assert_allclose(
            float(r["final_second_max_height_error"]),
            abs(a[-300:, 7] - 10).max(),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            float(r["final_second_max_vertical_speed"]),
            abs(a[-300:, 16]).max(),
            atol=1e-12,
        )
        assert abs(a[:, 19]).max() <= 2 + 1e-12
        assert (a[:, 8:12] >= 1152 - 1e-6).all() and (a[:, 8:12] <= 1857.5 + 1e-6).all()
    summary = []
    for condition in meta["conditions"]:
        for mixer in ["before", "after"]:
            data = [
                r for r in rows if r["condition"] == condition and r["mixer"] == mixer
            ]
            assert len(data) == (2 if condition == "nominal_quiet" else 64)
            item = dict(condition=condition, mixer=mixer, flights=len(data))
            for flag in [
                "passed",
                "yaw_passed",
                "altitude_passed",
                "ground",
                "tilt_failed",
                "height_band_failed",
                "height_tail_failed",
                "outbound_failed",
                "return_failed",
            ]:
                item[flag] = sum(r[flag] == "True" for r in data)
            item["minimum_height"] = min(float(r["min_height"]) for r in data)
            item["maximum_height"] = max(float(r["max_height"]) for r in data)
            item["worst_final_height_error"] = max(
                float(r["final_height_error"]) for r in data
            )
            summary.append(item)
    write_csv(out / "cells.csv", summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conditions = list(meta["conditions"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    x = np.arange(4)
    for j, mixer in enumerate(["before", "after"]):
        data = [r for r in summary if r["mixer"] == mixer]
        for ax, metric, title in [
            (axes[0, 0], "passed", "Complete maneuver pass fraction"),
            (axes[0, 1], "altitude_passed", "Altitude pass fraction"),
        ]:
            ax.bar(
                x + (j - 0.5) * 0.32,
                [r[metric] / r["flights"] for r in data],
                width=0.32,
                label=mixer,
            )
            ax.set(ylim=(0, 1.05), title=title, xticks=x, xticklabels=conditions)
            ax.tick_params(axis="x", labelrotation=15)
            ax.legend()
        ax = axes[1, j]
        for r in rows:
            if r["mixer"] == mixer:
                ax.scatter(
                    conditions.index(r["condition"]),
                    float(r["min_height"]),
                    s=12,
                    alpha=0.5,
                    color="tab:blue",
                )
        ax.axhline(9.5, color="red", linestyle="--", label="Minimum allowed height")
        ax.set(
            title=f"{mixer}: each flight minimum",
            ylabel="Height (m)",
            xticks=x,
            xticklabels=conditions,
        )
        ax.tick_params(axis="x", labelrotation=15)
        ax.legend()
    fig.suptitle(
        "Frozen controller | 388 flights, 194 paired mixer comparisons\n32 seeds per varied condition/sign; deterministic controls once per sign"
    )
    fig.savefig(out / "robustness.png", dpi=160)
    plt.close(fig)
    print(
        "AUDIT PASSED: 388 rows, 194 paired cases, input/source hashes, flags, and retained traces"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
