import experiment as ex
import jax.numpy as jnp
import numpy as np
import pytest
from maneuver_plan import make_plan
from recovery import runner, initialize_hover, motor_constants
from altitude_robustness import runner as old_runner
from altitude import Altitude, controller
from maneuver import build
from yaw_shaping import torque_bound


def test_disabled_changes_replay_existing_controller():
    plan = make_plan(max_acceleration=0.25 * torque_bound()["nominal_acceleration"])
    args = (
        np.array([123], dtype=np.uint64),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.full(1, 10.0),
    )
    baseline = np.asarray(old_runner(plan, "after", True, ticks=300)(*args))
    revised = np.asarray(runner(plan, "after", 0.0, 0.0, "stopped", ticks=300)(*args))
    np.testing.assert_allclose(revised[:, :, :20], baseline, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("strength", [0.8, 1.0, 1.2])
def test_hover_initialization_is_force_and_rpm_consistent(strength):
    plan = make_plan()
    regulator, _ = controller(True)
    sim = build(
        plan,
        "after",
        rate_controller=regulator,
        extra_archetypes=[Altitude()],
        sensor_noise=True,
    )
    euler = jnp.array([0.1, -0.05, 0.0])
    state = ex.initial_state(
        sim,
        jnp.array([1.0, 1.0, 0.4]),
        jnp.uint64(0),
        euler,
        jnp.zeros(3),
        jnp.zeros(3),
        jnp.float64(10.0),
    )
    assert np.all(np.asarray(sim.get(state, "motor_rpm", "drone")) == 0)
    state = initialize_hover(sim, state, euler, motor_constants(), strength)
    cfg, pwm_ref, rpm_ref, k, kq = motor_constants()
    k, kq = k * strength, kq * strength
    rpm = np.asarray(sim.get(state, "motor_rpm", "drone"))
    pwm = np.asarray(sim.get(state, "motor_pwm", "drone"))
    thrust = np.asarray(sim.get(state, "thrust", "drone"))
    torque = np.asarray(sim.get(state, "torque", "drone"))
    np.testing.assert_allclose(thrust, rpm**2 * k, rtol=1e-12)
    np.testing.assert_allclose(
        torque, rpm**2 * kq * np.asarray(cfg.frame.motor_matrix)[2], rtol=1e-12
    )
    np.testing.assert_allclose(np.interp(pwm, pwm_ref, rpm_ref), rpm, rtol=1e-12)
    np.testing.assert_allclose(
        thrust.sum() * np.cos(0.1) * np.cos(-0.05), cfg.mass * 9.81, rtol=1e-12
    )
    np.testing.assert_allclose(torque.sum(), 0, atol=1e-12)


def test_hover_initialization_runs_inside_batched_compilation():
    plan = make_plan(max_acceleration=0.25 * torque_bound()["nominal_acceleration"])
    args = (
        np.array([123, 124], dtype=np.uint64),
        np.array([[0.05, 0, 0], [-0.05, 0.05, 0]]),
        np.zeros((2, 3)),
        np.zeros((2, 3)),
        np.full(2, 10.0),
    )
    trace = np.asarray(
        runner(
            plan, "after", 4.0, 1.2, "hover", ticks=30, strength=0.8, rpm_noise="stress"
        )(*args)
    )
    assert trace.shape == (2, 30, 24) and np.isfinite(trace).all()
    assert (trace[:, :, 20:] > 0).all()
    assert abs(trace[:, 0, 7] - 10).max() < 1e-3
