import jax
import jax.numpy as jnp
import numpy as np
from rpm_feedback import measured_rpm


def test_exact_feedback_and_seeded_replay():
    rpm = jnp.array([0.0, 500.0, 2000.0, 5000.0], dtype=jnp.float64)
    seed = jnp.uint64(91)
    np.testing.assert_array_equal(measured_rpm(rpm, seed, 0.0, "exact"), rpm)
    first = measured_rpm(rpm, seed, 0.0, "stress")
    np.testing.assert_array_equal(first, measured_rpm(rpm, seed, 0.0, "stress"))
    assert not np.array_equal(first, measured_rpm(rpm, seed, 1 / 300, "stress"))
    assert not np.array_equal(first, measured_rpm(rpm, seed + 1, 0.0, "stress"))
    assert (first >= 0).all()


def test_noise_distribution_has_requested_scale_and_independent_rotors():
    rpm = jnp.full(4, 5000.0, dtype=jnp.float64)
    seed = jnp.uint64(91)
    clocks = jnp.arange(8192, dtype=jnp.float64) / 300
    residual = (
        np.asarray(
            jax.jit(jax.vmap(lambda t: measured_rpm(rpm, seed, t, "moderate")))(clocks)
        )
        - 5000
    )
    # Across time fixed bias is constant; standard deviation isolates white noise.
    np.testing.assert_allclose(residual.std(axis=0), np.sqrt(100**2 + 20**2), rtol=0.04)
    correlations = np.corrcoef(residual.T) - np.eye(4)
    assert abs(correlations).max() < 0.05
    assert np.isfinite(residual).all()
