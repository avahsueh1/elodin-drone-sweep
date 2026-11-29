import experiment as ex
import numpy as np
import pytest
from yaw_envelope import plan_for
from yaw_shaping import torque_bound, slew, build_shaped, make_runner


def test_torque_ceiling_and_slew():
    bound = torque_bound()
    np.testing.assert_allclose(
        bound["nominal_acceleration"], 0.41332141725746246, rtol=1e-12
    )
    for strength in [0.8, 1, 1.2, 1.6]:
        for fraction in [0.5, 1]:
            limit = strength * fraction * bound["nominal_acceleration"]
            old = 0.0
            for requested in [0.8, -0.8, 0.0001, -0.0001]:
                for _ in range(1000):
                    new = float(slew(old, requested, limit))
                    assert abs(new - old) * 300 <= limit + 1e-12
                    assert (
                        min(old, requested) - 1e-12
                        <= new
                        <= max(old, requested) + 1e-12
                    )
                    old = new


@pytest.mark.parametrize("variant", ["before", "after"])
def test_baseline_parity_and_independent_reference_scoring(variant):
    plan = plan_for(0.4, 1)
    ex.PROFILES["shaping_test"] = plan
    inputs = ex.trial_inputs(np.ones(3), np.ones(3), np.zeros(3, dtype=int), 20261204)
    original = ex.make_runner(ex.build(variant, "shaping_test"), 900)(*inputs)
    final, trace = make_runner(build_shaped(variant, "shaping_test", 1), 900, True)(
        *inputs, np.array([0, 1, 0.5])
    )
    for a, b in zip(original, final[:4]):
        np.testing.assert_allclose(
            np.asarray(a)[0], np.asarray(b)[0], rtol=1e-12, atol=1e-12
        )
    trace = np.asarray(trace)
    raw = plan[np.arange(900) // 300]
    error = trace[:, 300:, :3] - raw[None, 300:, :]
    shaped_error = error.copy()
    shaped_error[:, :, 2] = trace[:, 300:, 2] - trace[:, 300:, 3]
    np.testing.assert_allclose(
        np.asarray(final[0])[:, 0], (error**2).sum(axis=(1, 2)), rtol=1e-12
    )
    stats = np.asarray(final[4])
    np.testing.assert_allclose(
        stats[:, 0], (error[:, :, 2] ** 2).sum(axis=1), rtol=1e-12
    )
    np.testing.assert_allclose(
        stats[:, 11], (shaped_error**2).sum(axis=(1, 2)), rtol=1e-12
    )
    np.testing.assert_allclose(
        stats[:, 5], (shaped_error[:, :, 2] ** 2).sum(axis=1), rtol=1e-12
    )
    np.testing.assert_array_equal(stats[:, 2], 600)
    for row, fraction in [(1, 1), (2, 0.5)]:
        assert (
            np.max(np.abs(np.diff(trace[row, :, 3]))) * 300
            <= fraction * torque_bound()["nominal_acceleration"] + 1e-10
        )
    assert not np.allclose(stats[1:, 0], stats[1:, 5])
