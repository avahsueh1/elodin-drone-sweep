import numpy as np

from landing import LIMITS, study
from spin_braking import PROFILES, run


def test_braking_comparison():
    rows, tracks, history = run(2, 47)
    _, base, _ = study(2, 47, strategies=("flare",))
    np.testing.assert_allclose(tracks[:, :8], base, atol=1e-11)
    assert any(r["passed"] for r in rows if r["mode"] == "assisted")
    for i, r in enumerate(rows):
        cap = PROFILES[r["mode"]][0]
        assert 0 <= r["brake_peak_nm"] <= cap + 1e-10
        assert np.all(history[80:, i, 5 + r["motor"]] == 0)
        np.testing.assert_allclose(tracks[:150, i], base[:150, i % 8])
        assert r["passed"] == (
            r["outcome"] == "contact"
            and r["spin_dps"] < 90
            and all(0 <= r[k] <= v for k, v in LIMITS.items())
        )
        if not cap:
            assert r["brake_impulse_nms"] == 0
