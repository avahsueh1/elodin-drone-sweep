import numpy as np

from fixed_feedback import HIGH, LOW, Track, policies, run
from landing import LIMITS, study


def test_only_stock_motors():
    model = Track(np.array(["feedback"]), policies())
    for k in ("yaw_torque", "yaw_drag", "moment_offset"):
        assert getattr(model, k, None) is None
    model.active = np.ones(1, dtype=bool)
    rpm = np.array([[1350, 1000, 1050, 1500]])
    requested = np.array([[980, 1980, 2200, 1100]])
    np.testing.assert_allclose(
        model.update(rpm, requested), rpm + (requested - rpm) / 11
    )
    for ref, u, k in policies()["feedback"]:
        assert (u >= LOW).all() and (u <= HIGH).all()
        assert np.isfinite(k).all() and np.isfinite(ref).all()


def test_paired_baseline_and_scoring():
    rows, tracks, history = run(2, 47)
    _, base, _ = study(2, 47, strategies=("flare",))
    np.testing.assert_allclose(tracks[:, :8], base)
    for i, r in enumerate(rows):
        np.testing.assert_allclose(tracks[:80, i], base[:80, i % 8])
        assert np.all(history[80:, i, 5 + r["motor"]] == 0)
        assert r["passed"] == (
            r["outcome"] == "contact"
            and r["start_s"] is not None
            and all(0 <= r[k] <= v for k, v in LIMITS.items())
            and r["spin_dps"] < 90
        )
        if r["outcome"] == "contact":
            assert r["peak_tilt_deg"] >= r["tilt_deg"] and r["transverse_dps"] >= 0
        if r["mode"] != "flare":
            assert r["start_s"] == r["alarm_s"]
    assert any(r["passed"] for r in rows if r["mode"] == "feedback")
