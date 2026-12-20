import numpy as np

from adaptive_motor import Adaptive, run
from fixed_feedback import run as original
from landing import LIMITS


def test_no_extra_actuation():
    model = Adaptive(np.array(["adaptive"]))
    for k in ("yaw_torque", "yaw_drag", "moment_offset"):
        assert getattr(model, k, None) is None
    model.active = np.ones(1, dtype=bool)
    rpm = np.array([[1350, 1000, 1050, 1500]])
    requested = np.array([[980, 1980, 2200, 1100]])
    np.testing.assert_allclose(
        model.update(rpm, requested), rpm + (requested - rpm) / 11
    )


def test_paired_and_no_early_intervention():
    rows, tracks, history = run(2, 47)
    _, base, _ = original(2, 47)
    np.testing.assert_allclose(tracks[:, :2], base[:, 16:18])
    np.testing.assert_allclose(tracks[:80, :2], tracks[:80, 2:])
    assert np.all(history[80:, :, 6] == 0)
    assert any(row["plan_steps"] in (71, 75) for row in rows[2:])
    for r in rows:
        assert r["passed"] == (
            r["outcome"] == "contact"
            and r["spin_dps"] < 90
            and all(0 <= r[k] <= v for k, v in LIMITS.items())
        )
        assert r["alarm_s"] >= 8
