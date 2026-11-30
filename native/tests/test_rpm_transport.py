import jax
import jax.numpy as jnp
import numpy as np
from rpm_transport import advance, transport


def test_delayed_ramp_and_loss_hold_original_sample():
    state = jnp.zeros((33, 4))
    for tick in range(8):
        state, value = advance(state, jnp.full(4, tick + 10.0), tick, 2, tick in [4, 5])
        expected = [10, 10, 10, 11, 11, 11, 14, 15][tick]
        np.testing.assert_array_equal(value, np.full(4, expected))
        if tick == 5:
            np.testing.assert_allclose(state[32, 0], 4 / 300)
    assert state[32, 1] == 2


def test_first_packet_missing_does_not_leak_current_rpm():
    state, value = advance(jnp.zeros((33, 4)), jnp.full(4, 1234.0), 0, 0, True)
    np.testing.assert_array_equal(value, np.zeros(4))
    state, value = advance(state, jnp.full(4, 1500.0), 1, 0, False)
    np.testing.assert_array_equal(value, np.full(4, 1500.0))


def test_transport_profiles_jit_and_packet_schedule():
    def run(profile):
        def step(state, tick):
            state, value = transport(
                state, jnp.full(4, tick + 100.0), jnp.uint64(123), tick / 300, profile
            )
            return state, jnp.concatenate([value, state[32]])

        return jax.jit(
            lambda: jax.lax.scan(step, jnp.zeros((33, 4)), jnp.arange(600))[1]
        )()

    immediate = np.asarray(run("immediate"))
    np.testing.assert_array_equal(immediate[:, 0], np.arange(600) + 100)
    delayed = np.asarray(run("delay100"))
    np.testing.assert_array_equal(
        delayed[:, 0], np.maximum(0, np.arange(600) - 30) + 100
    )
    burst = np.asarray(run("burst200"))
    np.testing.assert_array_equal(np.where(burst[:, 6])[0], np.r_[30:90, 330:390])
    lost = np.asarray(run("loss20"))
    np.testing.assert_array_equal(lost, np.asarray(run("loss20")))
    assert 70 < lost[-1, 5] < 170


def test_native_immediate_transport_preserves_controller_and_delay_is_active():
    from maneuver_plan import make_plan
    from recovery import runner

    args = (
        np.array([123], dtype=np.uint64),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.array([10.0]),
    )

    def run(profile):
        return np.asarray(
            runner(
                make_plan(),
                "after",
                4.0,
                1.2,
                "stopped",
                ticks=120,
                strength=0.8,
                rpm_noise="stress",
                adaptive=True,
                corrected_torque=True,
                startup_braking=8.0,
                rpm_transport=profile,
            )(*args)
        )

    original = run(None)
    immediate = run("immediate")
    np.testing.assert_allclose(original, immediate[:, :, :29], atol=1e-10, rtol=1e-10)
    delayed = run("delay100_burst200")
    assert delayed.shape == (1, 120, 37) and np.isfinite(delayed).all()
    assert delayed[0, -1, 34] == 60
    np.testing.assert_allclose(delayed[0, :, 33].max(), 89 / 300)

