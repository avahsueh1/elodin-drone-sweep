"""Audit and summarize targeted torque-physics replays, not a fresh-seed study."""

import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    groups = {}
    for suffix in ["", "-corrected"]:
        path = Path("results/overshoot-probe" + suffix)
        meta = json.loads((path / "metadata.json").read_text())
        scores = {r["case"]: r for r in json.loads((path / "scores.json").read_text())}
        raw = path / "traces.npz"
        if raw.exists():
            assert hashlib.sha256(raw.read_bytes()).hexdigest() == meta["trace_sha256"]
            data = np.load(raw)
            compact = {}
            assert len(data.files) == len(scores) == 32
            for key in data.files:
                t = data[key]
                assert np.isfinite(t).all()
                # altitude_score includes the 10 m reference in its upper bound.
                np.testing.assert_allclose(
                    max(10.0, t[:, 7].max()), scores[key]["max_height"], atol=1e-10
                )
                np.testing.assert_allclose(
                    t[-1, 12], scores[key]["min_height"], atol=1e-10
                )
                ix = np.unique(
                    np.r_[
                        np.arange(0, len(t), 10),
                        len(t) - 1,
                        np.argmax(t[:, 7]),
                        np.argmin(t[:, 7]),
                    ]
                )
                compact[key] = t[ix]
            np.savez_compressed(path / "diagnostic-traces.npz", **compact)
            (path / "compact-metadata.json").write_text(
                json.dumps(
                    dict(
                        sha256=hashlib.sha256(
                            (path / "diagnostic-traces.npz").read_bytes()
                        ).hexdigest(),
                        source_sha256=meta["trace_sha256"],
                        selection="30 Hz plus final sample and height extrema; originally recorded at 300 Hz.",
                    ),
                    indent=2,
                )
                + "\n",
                newline="\n",
            )
        cm = json.loads((path / "compact-metadata.json").read_text())
        assert cm["source_sha256"] == meta["trace_sha256"]
        assert (
            hashlib.sha256((path / "diagnostic-traces.npz").read_bytes()).hexdigest()
            == cm["sha256"]
        )
        groups[suffix] = scores, np.load(path / "diagnostic-traces.npz")
    before, after = groups[""][0], groups["-corrected"][0]
    assert before.keys() == after.keys()
    summary = dict(
        pairs=len(before),
        saved=sum(not before[k]["passed"] and after[k]["passed"] for k in before),
        harmed=sum(before[k]["passed"] and not after[k]["passed"] for k in before),
        cases=[dict(case=k, before=before[k], after=after[k]) for k in before],
    )
    (Path("results/overshoot-probe") / "comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n", newline="\n"
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    key = "1.2_adaptive_after_stress_26"
    fig, axes = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, constrained_layout=True
    )
    for suffix, label, color in [
        ("", "Original torque model", "#c45c25"),
        ("-corrected", "Corrected torque model", "#1678b6"),
    ]:
        t = groups[suffix][1][key]
        axes[0].plot(t[:, 0], t[:, 7], color=color, label=label)
        axes[1].plot(
            t[:, 0], t[:, 42:46].sum(axis=1), color=color, label=label + ": actual lift"
        )
        axes[1].plot(
            t[:, 0],
            t[:, 18],
            color=color,
            ls="--",
            alpha=0.7,
            label=label + ": requested lift",
        )
    axes[0].axhspan(9.5, 10.5, color="#399d51", alpha=0.12, label="Allowed height band")
    axes[0].axhline(10, color="gray", ls=":", lw=1)
    axes[0].set(
        ylabel="Height (m)",
        title="Same noisy 120% motor-strength case; unchanged controller and fixed mixer",
    )
    axes[1].set(ylabel="Lift (N)", xlabel="Time (s)", xlim=(0, 6))
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig("results/overshoot-probe/comparison.png", dpi=160)
    plt.close(fig)
    print(
        "AUDIT PASSED",
        summary["pairs"],
        "pairs;",
        summary["saved"],
        "saved;",
        summary["harmed"],
        "harmed",
    )


if __name__ == "__main__":
    main()
