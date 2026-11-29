"""Independent saved-data audit and plots for altitude-hold flights."""

import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from maneuver_plan import Plan, score, trajectory


def report(out):
    out = Path(out)
    meta = json.loads((out / "metadata.json").read_text())
    rows = json.loads((out / "summary.json").read_text())
    assert (
        hashlib.sha256((out / "traces.npz").read_bytes()).hexdigest()
        == meta["trace_sha256"]
    )
    for path, digest in meta["source_sha256"].items():
        assert (
            hashlib.sha256(
                subprocess.check_output(
                    ["git", "show", meta["code_commit"] + ":" + path]
                )
            ).hexdigest()
            == digest
        ), path
    traces = np.load(out / "traces.npz")
    assert len(rows) == len(traces.files) == 4 and len({r["case"] for r in rows}) == 4
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        3, 2, figsize=(12, 9), sharex=True, constrained_layout=True
    )
    for col, sign in enumerate([1, -1]):
        data = meta["plans"][str(sign)]
        plan = Plan(**{k: data[k] for k in Plan.__dataclass_fields__})
        for r in [r for r in rows if r["sign"] == sign]:
            a = traces[r["case"]]
            assert a.shape == (round(plan.end * 300), 20) and np.isfinite(a).all()
            np.testing.assert_allclose(
                a[:, 0], np.arange(1, len(a) + 1) / 300, atol=1e-8, rtol=0
            )
            yaw = score(plan, a[:, :16])
            assert yaw["passed"] == r["yaw_passed"]
            altitude_ok = bool(
                a[-1, 12] >= 9.5
                and a[:, 7].max() <= 10.5
                and abs(a[-300:, 7] - 10).max() <= 0.1
                and abs(a[-300:, 16]).max() <= 0.1
            )
            assert altitude_ok == r["altitude"]["altitude_passed"]
            assert r["passed"] == (yaw["passed"] and altitude_ok)
            assert (a[:, 8:12] >= 1152 - 1e-6).all() and (
                a[:, 8:12] <= 1857.5 + 1e-6
            ).all()
            assert (
                (a[:, 17] >= 0).all()
                and (a[:, 17] <= 1).all()
                and abs(a[:, 19]).max() <= 2 + 1e-12
            )
            axes[0, col].plot(a[:, 0], np.degrees(np.unwrap(a[:, 3])), label=r["mixer"])
            axes[1, col].plot(a[:, 0], a[:, 7], label=r["mixer"])
            axes[2, col].plot(a[:, 0], a[:, 16], label=r["mixer"])
        axes[0, col].plot(
            a[:, 0], np.degrees(trajectory(plan, a[:, 0])[:, 0]), "k:", label="Plan"
        )
        axes[0, col].set_title(f"{sign * 90}° turn and return")
        axes[1, col].axhspan(
            9.5, 10.5, color="green", alpha=0.08, label="Height tolerance"
        )
        axes[1, col].axhline(10, color="gray", linestyle=":")
        axes[1, col].set_ylim(
            min(9.45, min(r["altitude"]["min_height"] for r in rows) - 0.05),
            max(10.55, max(r["altitude"]["max_height"] for r in rows) + 0.05),
        )
        for ax, label in zip(
            axes[:, col], ["Heading (degrees)", "Height (m)", "Vertical speed (m/s)"]
        ):
            ax.set(xlabel="Time (s)", ylabel=label)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
    fig.suptitle("Altitude feedback: 10 m target | nominal motors, no sensor noise")
    fig.savefig(out / "altitude_turn_and_return.png", dpi=160)
    plt.close(fig)
    print(
        "AUDIT PASSED: all four traces, source hashes, timing, PWM, integral bounds, yaw and altitude acceptance"
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    import sys

    report(sys.argv[1])
