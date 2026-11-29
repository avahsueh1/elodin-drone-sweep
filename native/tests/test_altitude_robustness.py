from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from altitude import altitude_measurement_noise
from altitude_robustness import inputs, runner
from maneuver_plan import make_plan
from yaw_shaping import torque_bound


def test_measurement_noise_repeatability_and_distinct_streams():
    seed = jnp.uint64(123)
    a = altitude_measurement_noise(seed, jnp.float64(1.0))
    np.testing.assert_array_equal(a, altitude_measurement_noise(seed, jnp.float64(1.0)))
    assert not np.array_equal(
        a, altitude_measurement_noise(seed, jnp.float64(1 + 1 / 300))
    )
    assert not np.array_equal(
        a, altitude_measurement_noise(jnp.uint64(124), jnp.float64(1.0))
    )
    sample = np.asarray(
        jax.vmap(lambda t: altitude_measurement_noise(seed, t))(jnp.arange(4096) / 300)
    )
    np.testing.assert_allclose(sample.std(axis=0), [0.03, 0.05], rtol=0.05)


def test_quiet_baseline_parity_and_noisy_replay():
    plan = make_plan(max_acceleration=0.25 * torque_bound()["nominal_acceleration"])
    args = (
        np.array([0, 0], dtype=np.uint64),
        np.zeros((2, 3)),
        np.zeros((2, 3)),
        np.zeros((2, 3)),
        np.full(2, 10.0),
    )
    quiet = np.asarray(runner(plan, "after", False, ticks=300)(*args))
    old = np.load(
        Path(__file__).resolve().parents[2] / "results/altitude-hold/traces.npz"
    )["1_after_planned"][:300]
    np.testing.assert_allclose(quiet[0], old, atol=1e-10, rtol=1e-10)
    noisy = runner(plan, "after", True, ticks=300)
    first = np.asarray(noisy(*args))
    second = np.asarray(noisy(*args))
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[0], first[1])
    assert not np.allclose(first[0], quiet[0], atol=1e-8)


def test_disturbance_inputs_are_bounded_and_repeatable():
    a, b = inputs(), inputs()
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    assert abs(a["euler"][:, :2]).max() <= np.radians(8)
    assert (a["euler"][:, 2] == 0).all()
    assert abs(a["body_rate"]).max() <= 0.3
    assert abs(a["velocity"]).max() <= 0.4
    assert a["height"].min() >= 9.9 and a["height"].max() <= 10.1
    assert len(set(a["noise_seed"])) == 32
