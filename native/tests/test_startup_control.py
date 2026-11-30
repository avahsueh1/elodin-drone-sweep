import numpy as np
from startup_control import braking


def test_braking_respects_motion_time_and_acceleration_limits():
    assert braking(1.0, -0.4, 0.0, 4.0) == 2.6
    assert braking(1.0, 0.4, 0.0, 4.0) == 1.0
    assert braking(1.0, -0.4, 1.5, 4.0) == 1.0
    assert braking(3.0, -0.4, 0.0, 8.0) == 4.0
    np.testing.assert_allclose(braking(1.0, -0.4, 1.25, 4.0), 1.8)
    assert braking(1.0, -0.4, 0.0, 0.0) == 1.0
