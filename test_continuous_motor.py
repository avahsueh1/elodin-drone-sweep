import numpy as np

from continuous_motor import Rolling, run
from landing import LIMITS


def test_actuators_unchanged():
    ctl = Rolling(1)
    for name in ("moment_offset", "yaw_torque", "yaw_drag"):
        assert getattr(ctl, name, None) is None
    ctl.active = np.ones(4, bool)
    rpm = np.full((4, 4), 1500.0)
    demand = np.tile([930, 1550, 2130, 1480], (4, 1))
    np.testing.assert_allclose(ctl.update(rpm, demand), rpm + (demand - rpm) / 11)


def test_rolling_horizon_and_scores():
    rows, tracks, history = run(2, 47)
    assert np.all(history[80:, :, 6] == 0)
    assert np.isfinite(tracks).all()
    for j in (0, 4):
        np.testing.assert_allclose(tracks[:81, j : j + 2], tracks[:81, j + 2 : j + 4])
        for i in range(j, j + 2):
            old, new = rows[i], rows[i + 2]
            assert old["updates"] == 0
            assert old["alarm_s"] == new["alarm_s"] >= 8
            assert old["plan_steps"] == new["plan_steps"]
            if new["plan_steps"]:
                assert new["updates"] == (new["plan_steps"] - 1) // 3
    assert any(r["variation"] > 0 for r in rows)
    for r in rows:
        assert r["passed"] == (
            r["outcome"] == "contact"
            and r["spin_dps"] < 90
            and all(0 <= r[k] <= v for k, v in LIMITS.items())
        )
