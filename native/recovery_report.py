"""Audit and summarize frozen recovery/lead evaluation without the SDK."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from maneuver_plan import make_plan, score
from yaw_tuning_analysis import write_csv


def read(path):
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        for k, v in list(r.items()):
            if v in ["True", "False"]:
                r[k] = v == "True"
            elif k not in ["case", "strategy", "motor_start", "mixer"]:
                r[k] = float(v)
    return rows


def selection(rows, baseline, kind):
    def key(r):
        return (r["sign"], r["motor_start"], r["mixer"], r["trial"])

    b = {key(r): r for r in baseline}
    scores = []
    for strategy in sorted({r["strategy"] for r in rows}):
        d = [r for r in rows if r["strategy"] == strategy]
        scores.append(
            dict(
                strategy=strategy,
                startup_gain=d[0]["startup_gain"],
                yaw_lead=d[0]["yaw_lead"],
                eligible=not any(b[key(r)]["passed"] and not r["passed"] for r in d),
                failures=sum(not r["passed"] for r in d),
                worst_height_error=max(r["peak_height_error"] for r in d),
                worst_overshoot=max(r["overshoot_deg"] for r in d),
                mean_heading_rms=float(np.mean([r["heading_rms_deg"] for r in d])),
            )
        )
    order = (
        (lambda r: (r["failures"], r["worst_height_error"], r["startup_gain"]))
        if kind == "startup"
        else (lambda r: (r["worst_overshoot"], r["mean_heading_rms"], r["yaw_lead"]))
    )
    return min((r for r in scores if r["eligible"]), key=order)


def report(out):
    out = Path(out)
    meta = json.loads((out / "metadata.json").read_text())
    chosen = json.loads((out / "selected.json").read_text())
    assert (
        hashlib.sha256((out / "selected.json").read_bytes()).hexdigest()
        == meta["selected_sha256"]
    )
    assert (
        hashlib.sha256((out / "selected_traces.npz").read_bytes()).hexdigest()
        == meta["trace_sha256"]
    )
    for p, h in meta["source_sha256"].items():
        assert (
            hashlib.sha256(
                subprocess.check_output(["git", "show", meta["code_commit"] + ":" + p])
            ).hexdigest()
            == h
        ), p
    training = read(out / "development.csv")
    rows = read(out / "evaluation.csv")
    assert len(training) == 448 and len(rows) == 1536
    assert len({r["case"] for r in rows}) == 1536
    initial = [r for r in training if r["strategy"].startswith("startup_")]
    baseline = [r for r in initial if r["strategy"] == "startup_0"]
    selected = selection(initial, baseline, "startup")
    assert selected == chosen["startup"]
    recovery = [r for r in initial if r["strategy"] == selected["strategy"]]
    leads = [dict(r, strategy="lead_0") for r in recovery] + [
        r for r in training if r["strategy"].startswith("lead_")
    ]
    assert selection(leads, recovery, "lead") == chosen["combined"]
    seeds = {}
    for stage, records in [("development", training), ("evaluation", rows)]:
        assert (
            hashlib.sha256((out / f"{stage}_inputs.npz").read_bytes()).hexdigest()
            == meta["input_hashes"][stage]
        )
        data = np.load(out / f"{stage}_inputs.npz")
        seeds[stage] = set(data["noise_seed"])
        for r in records:
            assert int(r["noise_seed"]) == int(data["noise_seed"][int(r["trial"])])
            assert r["passed"] == (
                r["yaw_passed"] and r["altitude_passed"] and not r["ground"]
            )
            assert all(
                np.isfinite(v) for v in r.values() if isinstance(v, (float, int))
            )
    assert not seeds["development"].intersection(seeds["evaluation"])
    previous = np.load("results/altitude-robustness/inputs.npz")["noise_seed"]
    assert not seeds["development"].intersection(previous) and not seeds[
        "evaluation"
    ].intersection(previous)
    pairs = []
    cells = []
    for start in ["stopped", "hover"]:
        for mixer in ["before", "after"]:
            base = {
                (r["sign"], r["trial"]): r
                for r in rows
                if r["motor_start"] == start
                and r["mixer"] == mixer
                and r["strategy"] == "baseline"
            }
            for strategy in ["baseline", "recovery", "combined"]:
                data = [
                    r
                    for r in rows
                    if r["motor_start"] == start
                    and r["mixer"] == mixer
                    and r["strategy"] == strategy
                ]
                assert len(data) == 128
                expected = (
                    (0.0, 0.0)
                    if strategy == "baseline"
                    else (chosen["startup"]["startup_gain"], 0.0)
                    if strategy == "recovery"
                    else (
                        chosen["combined"]["startup_gain"],
                        chosen["combined"]["yaw_lead"],
                    )
                )
                assert all((r["startup_gain"], r["yaw_lead"]) == expected for r in data)
                cell = dict(
                    motor_start=start,
                    mixer=mixer,
                    strategy=strategy,
                    flights=len(data),
                    passed=sum(r["passed"] for r in data),
                    yaw_passed=sum(r["yaw_passed"] for r in data),
                    altitude_passed=sum(r["altitude_passed"] for r in data),
                    ground=sum(r["ground"] for r in data),
                    lowest_height=min(r["min_height"] for r in data),
                    highest_height=max(r["max_height"] for r in data),
                    worst_overshoot=max(r["overshoot_deg"] for r in data),
                    mean_overshoot=float(np.mean([r["overshoot_deg"] for r in data])),
                    worst_final_height_error=max(r["final_height_error"] for r in data),
                    worst_return_error=max(r["return_error_deg"] for r in data),
                    saved=0,
                    harmed=0,
                )
                for r in data:
                    b = base[(r["sign"], r["trial"])]
                    assert r["noise_seed"] == b["noise_seed"]
                    saved = not b["passed"] and r["passed"]
                    harmed = b["passed"] and not r["passed"]
                    cell["saved"] += saved
                    cell["harmed"] += harmed
                    if strategy != "baseline":
                        pairs.append(
                            dict(
                                motor_start=start,
                                mixer=mixer,
                                strategy=strategy,
                                sign=r["sign"],
                                trial=r["trial"],
                                saved=saved,
                                harmed=harmed,
                                height_error_delta=r["peak_height_error"]
                                - b["peak_height_error"],
                                overshoot_delta=r["overshoot_deg"] - b["overshoot_deg"],
                            )
                        )
                cells.append(cell)
    write_csv(out / "cells.csv", cells)
    write_csv(out / "paired.csv", pairs)
    traces = np.load(out / "selected_traces.npz")
    for name in traces.files:
        a = traces[name]
        r = next(r for r in rows if r["case"] == name)
        plan = make_plan(r["sign"] * 90, max_acceleration=0.25 * 0.41332141725746246)
        assert a.shape == (round(plan.end * 300), 24) and np.isfinite(a).all()
        assert score(plan, a[:, :16])["passed"] == r["yaw_passed"]
        np.testing.assert_allclose(r["min_height"], a[-1, 12], atol=1e-12)
        np.testing.assert_allclose(
            r["final_second_height_error"], abs(a[-300:, 7] - 10).max(), atol=1e-12
        )
        assert (a[:, 8:12] >= 1152 - 1e-6).all() and (a[:, 8:12] <= 1857.5 + 1e-6).all()
    (out / "summary.json").write_text(json.dumps(cells, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for col, start in enumerate(["stopped", "hover"]):
        for j, mixer in enumerate(["before", "after"]):
            data = [
                r for r in cells if r["motor_start"] == start and r["mixer"] == mixer
            ]
            x = np.arange(3) + (j - 0.5) * 0.3
            axes[0, col].bar(
                x, [r["passed"] / r["flights"] for r in data], width=0.3, label=mixer
            )
            axes[1, col].bar(
                x, [r["mean_overshoot"] for r in data], width=0.3, label=mixer
            )
        axes[0, col].set(
            title=f"{start} motors: complete pass fraction", ylim=(0, 1.05)
        )
        axes[1, col].set(title=f"{start} motors: mean peak overshoot", ylabel="Degrees")
        for ax in axes[:, col]:
            ax.set_xticks(range(3), ["baseline", "recovery", "combined"])
            ax.legend()
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Fresh evaluation: 64 paired seeds per turn direction; frozen development selection"
    )
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)
    print(
        "AUDIT PASSED: frozen selection reproduced from development only; inputs/source hashes, fresh seeds, paired rows and retained traces"
    )
    print(json.dumps(cells, indent=2))


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
