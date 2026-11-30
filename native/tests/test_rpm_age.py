import jax.numpy as jnp
import numpy as np
from rpm_age import compensate


def test_projection_reconstructs_changing_commands_from_delayed_held_samples():
    history = jnp.zeros((92, 4))
    values = []
    for tick in range(120):
        target = np.full(4, 2000.0 if tick < 50 else 500.0)
        actual = np.full(4, 100.0) if tick == 0 else 0.9 * values[-1] + 0.1 * target
        values.append(actual)
        stamp = max(0, tick - 30)
        if 40 <= tick < 80:
            stamp = 9  # Packet delivered at tick 39 remains held through outage.
        age = (tick - stamp) / 300
        history, effective = compensate(
            history,
            jnp.array(values[stamp]),
            age,
            tick / 300,
            jnp.array(target),
            0.9,
            0.001,
        )
        np.testing.assert_allclose(effective, actual, atol=1e-8)


def test_fresh_identity_and_continuous_age_weight():
    history = jnp.full((92, 4), 1000.0)
    received = jnp.full(4, 100.0)
    _, fresh = compensate(history, received, 0.0, 1.0, jnp.full(4, 1000.0), 0.9, 0.1)
    np.testing.assert_array_equal(fresh, received)
    _, blended = compensate(history, received, 0.05, 1.0, jnp.full(4, 1000.0), 0.9, 0.1)
    np.testing.assert_allclose(blended, 100 + 0.5 * (1000 - 900 * 0.9**15 - 100))
    _, stale = compensate(history, received, 1.0, 1.0, jnp.full(4, 1000.0), 0.9, 0.1)
    np.testing.assert_allclose(stale, 1000.0)


def test_native_projection_preserves_fresh_feedback_and_changes_stale_feedback():
    from maneuver_plan import make_plan
    from recovery import runner

    args = (
        np.array([123], dtype=np.uint64),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.array([10.0]),
    )

    def run(profile, policy):
        return np.asarray(
            runner(
                make_plan(),
                "after",
                4.0,
                1.2,
                "stopped",
                ticks=120,
                strength=1.2,
                rpm_noise="stress",
                adaptive=True,
                corrected_torque=True,
                startup_braking=8.0,
                rpm_transport=profile,
                rpm_age_policy=policy,
            )(*args)
        )

    baseline = run("immediate", "baseline")
    fresh = run("immediate", "age10")
    np.testing.assert_allclose(fresh[:, :, :37], baseline, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(fresh[:, :, 37:41], fresh[:, :, 29:33])
    delayed = run("delay100_burst200", "age10")
    assert delayed.shape == (1, 120, 41) and np.isfinite(delayed).all()
    assert delayed[0, 60, 37:41].mean() > delayed[0, 60, 29:33].mean() + 1000
