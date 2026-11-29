import numpy as np
from yaw_envelope import plan_for


def test_dwell_changes_preserve_duration_command_balance_and_rp():
    reference = plan_for(0.8, 1)
    for dwell in [1, 2, 4, 8]:
        plan = plan_for(0.8, dwell)
        assert plan.shape == (18, 3)
        np.testing.assert_array_equal(plan[[0, -1]], 0)
        np.testing.assert_array_equal(plan[:, :2], reference[:, :2])
        assert np.count_nonzero(plan[:, 2] == 0.8) == 8
        assert np.count_nonzero(plan[:, 2] == -0.8) == 8
        assert np.count_nonzero(np.diff(plan[1:17, 2])) == 16 // dwell - 1
