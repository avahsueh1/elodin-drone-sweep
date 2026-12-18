import numpy as np

from resilience import CASES, fuse, simulate


def test_missing_fix_is_ignored():
    x = np.zeros((2, 2))
    v = x.copy()
    sample = np.array([[np.nan, np.nan], [1.0, 1.0]])
    fuse(x, v, sample, sample, np.array([False, True]))
    np.testing.assert_allclose(x, [[0, 0], [0.35, 0.35]])
    np.testing.assert_allclose(v, [[0, 0], [0.55, 0.55]])


def test_paired_flights():
    rows, data = simulate(2, 47)
    assert data.shape == (240, 2 * len(CASES), 9)
    np.testing.assert_allclose(np.linalg.norm(data[:, :, 3:7], axis=2), 1, atol=1e-9)
    for name in list(CASES)[3:]:
        i = list(CASES).index(name) * 2
        np.testing.assert_allclose(data[:80, i : i + 2], data[:80, 2:4])
    assert all(
        r["stop_s"] < 24 and not r["passed"] and r["final_window_m"] is None
        for r in rows[-2:]
    )
    assert all(r["passed"] for r in rows[:2])
    assert not np.allclose(data[120, 10:12, :2], data[120, 12:14, :2])
