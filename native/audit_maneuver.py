"""Audit saved first-milestone flights without the Elodin SDK."""

import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from maneuver_plan import Plan, trajectory


def audit(out):
    out = Path(out)
    metadata = json.loads((out / "metadata.json").read_text())
    rows = json.loads((out / "summary.json").read_text())
    assert (
        hashlib.sha256((out / "traces.npz").read_bytes()).hexdigest()
        == metadata["trace_sha256"]
    )
    for path, digest in metadata["source_sha256"].items():
        assert (
            hashlib.sha256(
                subprocess.check_output(
                    ["git", "show", metadata["code_commit"] + ":" + path]
                )
            ).hexdigest()
            == digest
        ), path
    traces = np.load(out / "traces.npz")
    assert len(rows) == len(traces.files) == 8
    assert len({r["case"] for r in rows}) == 8
    for row in rows:
        data = metadata["plans"][str(row["sign"])]
        plan = Plan(**{k: data[k] for k in Plan.__dataclass_fields__})
        a = traces[row["case"]]
        assert a.shape == (round(plan.end * plan.hz), 16) and np.isfinite(a).all()
        t = np.arange(1, len(a) + 1) / plan.hz
        np.testing.assert_allclose(a[:, 0], t, atol=1e-8, rtol=0)
        for name, start, destination in [
            ("outbound", plan.start + plan.duration, np.radians(plan.angle_deg)),
            ("returned", plan.return_start + plan.duration, 0.0),
        ]:
            # Integer windows independently avoid floating-time boundary ambiguity.
            end = round((start + plan.settle) * plan.hz)
            tail = a[end - plan.hz : end]
            error = np.abs(
                np.arctan2(
                    np.sin(tail[:, 3] - destination), np.cos(tail[:, 3] - destination)
                )
            )
            passed = bool(
                (error <= np.radians(5)).all() and (np.abs(tail[:, 6]) <= 0.05).all()
            )
            assert passed == row[name]["passed"]
            np.testing.assert_allclose(
                np.degrees(error[-1]), row[name]["final_error_deg"], atol=1e-10
            )
        env = a[-1, -4:]
        envelope = bool(
            env[2] == 0
            and env[3] == 0
            and env[1] <= np.radians(15)
            and abs(a[:, 6]).max() <= 0.8
        )
        assert row["passed"] == (
            row["outbound"]["passed"] and row["returned"]["passed"] and envelope
        )
        reference = trajectory(plan, t)
        assert abs(reference[:, 1]).max() <= plan.max_rate + 1e-10
        assert abs(reference[:, 2]).max() <= plan.max_acceleration + 1e-10
        assert (a[:, 8:12] >= 1152 - 1e-6).all() and (a[:, 8:12] <= 1857.5 + 1e-6).all()
    print(
        "PASS: eight unique finite flights; source/trace hashes; timing; independent endpoint acceptance; plan acceleration/rate limits; PWM bounds."
    )


if __name__ == "__main__":
    import sys

    audit(sys.argv[1])
