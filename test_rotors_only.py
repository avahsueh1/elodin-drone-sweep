import numpy as np

from fault_hover import AXES
from landing import LIMITS, study
from model import ARMS
from navigation import MIX
from rotors_only import PROFILES, Rebalance, run


def test_frame_translation():
    # Verify the modeled offset against independent lever-arm cross products.
    for motor in range(4):
        thrust = np.array([2.0, 3.0, 4.0, 5.0])
        thrust[motor] = 0.0
        moved = ARMS + ARMS[motor] * (0.1 / 0.24)
        forces = np.zeros_like(moved)
        forces[:, 2] = thrust
        actual = np.cross(moved, forces).sum(axis=0)
        np.testing.assert_allclose(
            actual[:2], thrust @ AXES + thrust.sum() * AXES[motor] * (0.1 / 0.24)
        )
        assert actual[2] == 0.0
        net = thrust @ MIX
        np.testing.assert_allclose(net[3], thrust @ MIX[:, 3], atol=1e-14)


def test_no_brake_and_paired_descent():
    model = Rebalance(np.array(list(PROFILES)))
    assert getattr(model, "yaw_drag", None) is None
    assert getattr(model, "yaw_torque", None) is None
    rows, tracks, history = run(2, 47)
    _, ref, _ = study(2, 47, strategies=("flare",))
    np.testing.assert_allclose(tracks[:, :8], ref)
    for i, r in enumerate(rows):
        np.testing.assert_allclose(tracks[:80, i], ref[:80, i % 8])
        assert np.all(history[80:, i, r["motor"] + 5] == 0)
        assert r["passed"] == (
            r["outcome"] == "contact"
            and r["spin_dps"] < 90
            and all(0 <= r[k] <= v for k, v in LIMITS.items())
        )
    assert any(r["passed"] for r in rows if r["mode"] == "shift")
