import experiment as ex
import numpy as np
from followup import trace_runner
from yaw_envelope import plan_for
from yaw_tuning import BASE, build_tuned, make_runner, candidates


def test_tuning_baseline_matches_original_and_streamed_metrics_match_trace():
    ex.PROFILES["tuning_test"] = plan_for(0.4, 1)
    inputs = ex.trial_inputs(np.ones(2), np.ones(2), np.arange(2), 20261201)
    final, trace = trace_runner(ex.build("after", "tuning_test"), 600)(*inputs)
    tuned = make_runner(build_tuned("after", "tuning_test", 1), 600)(
        *inputs, np.tile(BASE, (2, 1))
    )
    for a, b in zip(final, tuned[:4]):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
    error = np.asarray(trace)[:, 300:, :3] - np.array([0.2, 0.1, 0.4])
    stats = np.asarray(tuned[4])
    np.testing.assert_allclose(
        stats[:, 0], np.sum(error[:, :, 2] ** 2, axis=1), rtol=1e-12
    )
    np.testing.assert_allclose(
        stats[:, 1], np.sum(error[:, :, :2] ** 2, axis=(1, 2)), rtol=1e-12
    )
    np.testing.assert_array_equal(stats[:, 2], 300)
    np.testing.assert_array_equal(stats[:, 4], 75)


def test_candidate_grid_contains_controls():
    for strength in [0.8, 1.0, 1.2, 1.6]:
        grid = candidates(strength)
        assert len(grid) == 55
        np.testing.assert_array_equal(grid[0], BASE)
        np.testing.assert_array_equal(grid[-1], BASE / strength)
