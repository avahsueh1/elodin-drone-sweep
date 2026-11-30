import numpy as np
import pytest
from strength_observer import update


@pytest.mark.parametrize("strength", [0.8, 1.0, 1.2])
def test_impulse_observer_recovers_strength_with_fixed_velocity_bias(strength):
    rpm = np.full(4, 10000.0)
    k = 9.81 / np.sum(rpm**2)
    state = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    for tick in range(601):
        t = tick / 300
        velocity = -0.17 + (strength - 1) * 9.81 * t + 0.03
        state = update(state, rpm, velocity, 1.0, t, k, 1.0)
    assert abs(state[0] - strength) < 0.001


def test_low_excitation_does_not_create_spurious_strength():
    state = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    for tick in range(151):
        state = update(
            state, np.zeros(4), 100 * np.sin(tick), 1.0, tick / 300, 1e-8, 1.0
        )
    assert state[0] == 1 and np.isfinite(state).all()


def test_adaptive_controller_compiles_with_noisy_feedback():
    from recovery import runner
    from maneuver_plan import make_plan

    args = (
        np.array([183], dtype=np.uint64),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.zeros((1, 3)),
        np.array([10.0]),
    )
    trace = np.asarray(
        runner(
            make_plan(),
            "after",
            4.0,
            1.2,
            "stopped",
            ticks=200,
            strength=0.8,
            rpm_noise="stress",
            adaptive=True,
        )(*args)
    )
    assert trace.shape == (1, 200, 29) and np.isfinite(trace).all()
    assert ((trace[:, :, 24] >= 0.6) & (trace[:, :, 24] <= 1.4)).all()
    assert trace[0, -1, 24] < 0.95
