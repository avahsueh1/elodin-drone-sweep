import numpy as np

from fault_hover import MAX, MIN, Monitor
from resilience import simulate
from rotor_out import study


def test_rotor_out():
    rows, poses, history = study(2, 47, modes=("previous", "recovery", "delay50"))
    assert all(r["detected"] == r["lost"] for r in rows)
    for j in range(4):
        i = 2 * j
        np.testing.assert_allclose(poses[:80, i : i + 2], poses[:80, i + 8 : i + 10])
        np.testing.assert_allclose(
            history[:80, i : i + 2], history[:80, i + 16 : i + 18]
        )
        assert np.all(history[80:, i + 8 : i + 10, 6 + j] == 0)
        healthy = np.delete(history[80:, i + 8 : i + 10, 6:], j, axis=2)
        assert healthy.min() >= MIN - 1e-9 and healthy.max() <= MAX + 1e-9
    _, ref = simulate(
        2,
        47,
        cases={"loss": (1, 0, True, 0)},
        controller=Monitor(np.ones(2, bool), 0, 0),
    )
    np.testing.assert_allclose(poses[:, :2], ref)
    assert not any(x["passed"] for x in rows[:8])
    assert any(x["passed"] for x in rows[8:16])
    assert all(x["spin_24_dps"] > 180 for x in rows if x["passed"])
