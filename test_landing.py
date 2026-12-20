import numpy as np

from landing import LIMITS, score, study


def test_all_five_limits_are_required():
    assert score(LIMITS) == (True, True)
    for key in LIMITS:
        assert score({**LIMITS, key: LIMITS[key] + 0.001}) == (key == "spin_dps", False)


def test_paired_descent():
    rows, tracks, history = study(2, 47)
    np.testing.assert_allclose(tracks[:125, :8], tracks[:125, 8:16])
    assert np.isfinite(tracks).all()
    for i, r in enumerate(rows):
        assert r["alarm_s"] >= 8
        assert (history[80:, i, 5 + r["motor"]] == 0).all()
        frame = int(np.ceil(r["end_s"] * 10 - 1e-6)) - 1
        if r["outcome"] == "contact":
            assert tracks[frame, i, 2] <= 0 < tracks[frame - 1, i, 2]
            np.testing.assert_allclose(-history[frame, i, 5], r["sink_mps"])
            assert r["alarm_s"] < r["start_s"] < r["end_s"]
            assert (r["approach"], r["passed"]) == score(r)
        else:
            assert not r["passed"] and not r["approach"]
    assert sum(r["approach"] for r in rows[8:16]) > sum(r["approach"] for r in rows[:8])
