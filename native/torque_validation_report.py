"""Audit saved fresh-seed torque comparisons without the SDK."""

import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
from yaw_tuning_analysis import write_csv


def report():
    root = Path("results/torque-validation")
    rows = []
    metas = []
    for strength in [0.8, 1.0, 1.2]:
        p = root / f"strength-{strength:g}"
        meta = json.loads((p / "metadata.json").read_text())
        assert meta["seed"] == 20261211 and meta["seed_indices"] == 64
        for name, digest in meta["hashes"].items():
            assert hashlib.sha256((p / name).read_bytes()).hexdigest() == digest
        data = np.load(p / "inputs.npz")
        seeds = set(data["noise_seed"])
        assert len(seeds) == 64
        for old in Path("results").glob("**/*inputs.npz"):
            if "torque-validation" not in str(old):
                previous = np.load(old)
                if "noise_seed" in previous:
                    assert not seeds.intersection(previous["noise_seed"].ravel())
        r = json.loads((p / "flights.json").read_text())
        keys = [
            "corrected_torque",
            "rpm_noise",
            "motor_start",
            "sign",
            "mixer",
            "trial",
        ]
        expected = set(
            itertools.product(
                [False, True],
                ["exact", "moderate", "stress"],
                ["stopped", "hover"],
                [-1, 1],
                ["before", "after"],
                range(64),
            )
        )
        assert len(r) == 3072 and {tuple(a[k] for k in keys) for a in r} == expected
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
        lookup = {a["case"]: a for a in r}
        traces = np.load(p / "traces.npz")
        for name in traces.files:
            t = traces[name]
            a = lookup[name]
            assert np.isfinite(t).all() and t.shape[1] == 29
            np.testing.assert_allclose(t[-1, 12], a["min_height"], atol=1e-10)
            np.testing.assert_allclose(
                max(10, t[:, 7].max()), a["max_height"], atol=1e-10
            )
        rows += r
        metas.append(meta)
    assert len({m["code_commit"] for m in metas}) == 1
    assert len({m["hashes"]["inputs.npz"] for m in metas}) == 1
    cells = []
    fields = ["strength", "corrected_torque", "rpm_noise", "motor_start", "mixer"]
    for values in itertools.product(
        [0.8, 1.0, 1.2],
        [False, True],
        ["exact", "moderate", "stress"],
        ["stopped", "hover"],
        ["before", "after"],
    ):
        g = [r for r in rows if tuple(r[k] for k in fields) == values]
        cells.append(
            dict(
                zip(fields, values),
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
    lookup = {(r["strength"], r["case"]): r for r in rows}
    pairs = [
        (lookup[(r["strength"], r["case"].replace("True_", "False_", 1))], r)
        for r in rows
        if r["corrected_torque"]
    ]
    summary = dict(
        flights=len(rows),
        pairs=len(pairs),
        saved=sum(not b["passed"] and a["passed"] for b, a in pairs),
        harmed=sum(b["passed"] and not a["passed"] for b, a in pairs),
        mixer_outcome_changes=sum(
            r["passed"]
            != lookup[(r["strength"], r["case"].replace("_after_", "_before_"))][
                "passed"
            ]
            for r in rows
            if r["mixer"] == "after"
        ),
        ground_crossings=sum(r["ground"] for r in rows),
        cells=cells,
    )
    write_csv(root / "cells.csv", cells)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, start in zip(axes, ["stopped", "hover"]):
        for corrected, color in [(False, "#c45c25"), (True, "#1678b6")]:
            for mixer, style in [("before", "--"), ("after", "-")]:
                group = [
                    r
                    for r in cells
                    if r["motor_start"] == start
                    and r["rpm_noise"] == "stress"
                    and r["mixer"] == mixer
                    and r["corrected_torque"] == corrected
                ]
                ax.plot(
                    [r["strength"] for r in group],
                    [r["passed"] for r in group],
                    style,
                    marker="o",
                    color=color,
                    label=f"{'Corrected' if corrected else 'Original'} physics, {mixer} mixer",
                )
        ax.set(
            title=start + " motors: stress RPM noise",
            xlabel="Motor strength / nominal",
            ylabel="Complete passes / 128",
            ylim=(0, 132),
            xticks=[0.8, 1.0, 1.2],
        )
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7)
    fig.suptitle(
        "Frozen adaptive controller: 64 fresh paired seeds, both turn directions"
    )
    fig.savefig(root / "comparison.png", dpi=160)
    plt.close(fig)
    (root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", newline="\n"
    )
    print(
        "AUDIT PASSED", json.dumps({k: v for k, v in summary.items() if k != "cells"})
    )
    for strength in [0.8, 1.0, 1.2]:
        for corrected in [False, True]:
            g = [
                r
                for r in rows
                if r["strength"] == strength and r["corrected_torque"] == corrected
            ]
            print(
                strength,
                corrected,
                sum(r["passed"] for r in g),
                len(g),
                min(r["min_height"] for r in g),
                max(r["max_height"] for r in g),
            )


if __name__ == "__main__":
    report()
