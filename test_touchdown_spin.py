import numpy as np

from landing import LIMITS, study
from touchdown_spin import PROFILES, run


def test_matched_comparisons():
    count = 2
    rows, tracks, history = run(count, 47)
    prior, old, _ = study(count, 47)
    n = 4 * count
    assert len(rows) == n * len(PROFILES)
    np.testing.assert_allclose(tracks[:, :n], old[:, n : 2 * n], atol=1e-10)
    np.testing.assert_allclose(tracks[:, n : 2 * n], old[:, 3 * n :], atol=1e-10)
    for r, ref in zip(rows[:n], prior[n : 2 * n]):
        for key in LIMITS:
            assert r[key] == ref[key]
    np.testing.assert_allclose(tracks[:117, :n], tracks[:117, 2 * n : 3 * n])
    assert all(x["spin_dps"] > 90 for x in rows[: 3 * n] if x["outcome"] == "contact")
    assert np.isfinite(history).all()
    for i, row in enumerate(rows):
        assert (history[80:, i, row["motor"] + 5] == 0).all()
        if row["passed"]:
            assert row["outcome"] == "contact" and all(
                row[k] <= v for k, v in LIMITS.items()
            )
