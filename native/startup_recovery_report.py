"""Independent audit of selection and held-out startup-recovery results."""

import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from yaw_tuning_analysis import write_csv


def report():
    root = Path("results/startup-recovery")
    selected = json.loads((root / "selected.json").read_text())
    selected_hash = hashlib.sha256((root / "selected.json").read_bytes()).hexdigest()
    stages = {}
    metas = []
    seeds = {}
    for stage, n, seed in [("development", 12, 20261212), ("evaluation", 64, 20261213)]:
        rows = []
        gains = (
            [0.0, 2.0, 4.0, 8.0] if stage == "development" else [0.0, selected["gain"]]
        )
        for strength in [0.8, 1.0, 1.2]:
            p = root / stage / f"strength-{strength:g}"
            m = json.loads((p / "metadata.json").read_text())
            assert (m["stage"], m["strength"], m["seed"], m["n"], m["gains"]) == (
                stage,
                strength,
                seed,
                n,
                gains,
            )
            assert m["selection_sha256"] == (
                None if stage == "development" else selected_hash
            )
            for name, digest in m["hashes"].items():
                assert hashlib.sha256((p / name).read_bytes()).hexdigest() == digest
            data = np.load(p / "inputs.npz")
            seedset = set(data["noise_seed"])
            assert len(seedset) == n
            if stage in seeds:
                assert seeds[stage] == seedset
            seeds[stage] = seedset
            for old in Path("results").glob("**/*inputs.npz"):
                if "startup-recovery" not in str(old):
                    previous = np.load(old)
                    if "noise_seed" in previous:
                        assert not seedset.intersection(previous["noise_seed"].ravel())
            r = json.loads((p / "flights.json").read_text())
            keys = ["gain", "rpm_noise", "motor_start", "sign", "mixer", "trial"]
            expected = set(
                itertools.product(
                    gains,
                    ["moderate", "stress"],
                    ["stopped", "hover"],
                    [-1, 1],
                    ["before", "after"],
                    range(n),
                )
            )
            assert (
                len(r) == len(expected)
                and {tuple(a[k] for k in keys) for a in r} == expected
            )
            lookup = {a["case"]: a for a in r}
            assert len(lookup) == len(r)
            for a in r:
                assert a["strength"] == strength and a["noise_seed"] == int(
                    data["noise_seed"][a["trial"]]
                )
                assert all(
                    np.isfinite(v) for v in a.values() if isinstance(v, (float, int))
                )
                band = a["min_height"] >= 9.5 and a["max_height"] <= 10.5
                settled = (
                    a["final_second_height_error"] <= 0.1
                    and a["final_second_vertical_speed"] <= 0.1
                )
                assert a["altitude_passed"] == (band and settled and not a["ground"])
                assert a["passed"] == (
                    a["altitude_passed"] and a["yaw_passed"] and not a["ground"]
                )
            traces = np.load(p / "traces.npz")
            for name in traces.files:
                t = traces[name]
                a = lookup[name]
                assert t.shape[1] == 29 and np.isfinite(t).all()
                np.testing.assert_allclose(t[-1, 12], a["min_height"], atol=1e-10)
                np.testing.assert_allclose(
                    max(10, t[:, 7].max()), a["max_height"], atol=1e-10
                )
            rows += r
            metas.append(m)
        stages[stage] = rows
    assert not seeds["development"].intersection(seeds["evaluation"])
    assert {m["code_commit"] for m in metas} == {selected["code_commit"]}

    def key(r):
        return (
            r["strength"],
            r["rpm_noise"],
            r["motor_start"],
            r["sign"],
            r["mixer"],
            r["trial"],
        )

    base = {key(r): r for r in stages["development"] if r["gain"] == 0}
    candidates = []
    for gain in [0.0, 2.0, 4.0, 8.0]:
        g = [r for r in stages["development"] if r["gain"] == gain]
        candidates.append(
            dict(
                gain=gain,
                harmed=sum(base[key(r)]["passed"] and not r["passed"] for r in g),
                failures=sum(not r["passed"] for r in g),
                worst_height_error=max(r["peak_height_error"] for r in g),
            )
        )
    assert candidates == selected["candidates"]
    best = min(
        (c for c in candidates if c["harmed"] == 0),
        key=lambda c: (c["failures"], c["worst_height_error"], c["gain"]),
    )
    assert (
        best["gain"] == selected["gain"]
        and best["failures"] < candidates[0]["failures"]
    )
    rows = stages["evaluation"]
    base = {key(r): r for r in rows if r["gain"] == 0}
    new = [r for r in rows if r["gain"] != 0]
    cells = []
    fields = ["strength", "gain", "rpm_noise", "motor_start", "mixer"]
    for v in itertools.product(
        [0.8, 1.0, 1.2],
        [0.0, selected["gain"]],
        ["moderate", "stress"],
        ["stopped", "hover"],
        ["before", "after"],
    ):
        g = [r for r in rows if tuple(r[k] for k in fields) == v]
        cells.append(
            dict(
                zip(fields, v),
                flights=len(g),
                passed=sum(a["passed"] for a in g),
                yaw_passed=sum(a["yaw_passed"] for a in g),
                settled=sum(
                    a["final_second_height_error"] <= 0.1
                    and a["final_second_vertical_speed"] <= 0.1
                    for a in g
                ),
                min_height=min(a["min_height"] for a in g),
                max_height=max(a["max_height"] for a in g),
            )
        )

    def mixkey(r):
        return (
            r["strength"],
            r["gain"],
            r["rpm_noise"],
            r["motor_start"],
            r["sign"],
            r["trial"],
        )

    original = {mixkey(r): r for r in rows if r["mixer"] == "before"}
    summary = dict(
        gain=selected["gain"],
        development_flights=len(stages["development"]),
        evaluation_flights=len(rows),
        baseline_passed=sum(r["passed"] for r in base.values()),
        selected_passed=sum(r["passed"] for r in new),
        selected_flights=len(new),
        saved=sum(not base[key(r)]["passed"] and r["passed"] for r in new),
        harmed=sum(base[key(r)]["passed"] and not r["passed"] for r in new),
        mixer_outcome_changes=sum(
            r["passed"] != original[mixkey(r)]["passed"]
            for r in rows
            if r["mixer"] == "after"
        ),
        ground_crossings=sum(r["ground"] for r in rows),
        cells=cells,
    )
    write_csv(root / "cells.csv", cells)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", newline="\n"
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, start in zip(axes, ["stopped", "hover"]):
        for gain, color in [(0.0, "#c45c25"), (selected["gain"], "#1678b6")]:
            for mixer, style in [("before", "--"), ("after", "-")]:
                g = [
                    r
                    for r in cells
                    if r["motor_start"] == start
                    and r["rpm_noise"] == "stress"
                    and r["mixer"] == mixer
                    and r["gain"] == gain
                ]
                ax.plot(
                    [r["strength"] for r in g],
                    [r["min_height"] for r in g],
                    style,
                    marker="o",
                    color=color,
                    label=f"gain {gain:g}, {mixer} mixer",
                )
        ax.axhline(9.5, color="red", alpha=0.5, label="Lower height limit")
        ax.set(
            title=start + " motors, stress RPM",
            xlabel="Motor strength / nominal",
            ylabel="Lowest height (m)",
            xticks=[0.8, 1.0, 1.2],
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.suptitle("Startup recovery: 64 fresh paired seed indices, both turn directions")
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    print(
        "AUDIT PASSED", json.dumps({k: v for k, v in summary.items() if k != "cells"})
    )
    for strength in [0.8, 1.0, 1.2]:
        for gain in [0.0, selected["gain"]]:
            g = [r for r in rows if r["strength"] == strength and r["gain"] == gain]
            print(
                strength,
                gain,
                sum(r["passed"] for r in g),
                len(g),
                min(r["min_height"] for r in g),
                max(r["max_height"] for r in g),
            )


if __name__ == "__main__":
    report()
