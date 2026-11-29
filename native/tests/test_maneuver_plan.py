import numpy as np
import pytest
from maneuver_plan import make_plan, trajectory, score


@pytest.mark.parametrize("angle", [90, -90, 30, -30])
def test_rest_to_rest_plan_and_exact_limits(angle):
    plan = make_plan(angle, max_acceleration=0.1033)
    times = np.linspace(plan.start, plan.start + plan.duration, 10001)
    ref = trajectory(plan, times)
    assert abs(ref[:, 1]).max() <= plan.max_rate + 1e-12
    assert abs(ref[:, 2]).max() <= plan.max_acceleration + 1e-12
    np.testing.assert_allclose(
        ref[[0, -1]], [[0, 0, 0], [np.radians(angle), 0, 0]], atol=1e-12
    )
    np.testing.assert_allclose(
        np.trapezoid(ref[:, 1], times), np.radians(angle), atol=1e-10
    )
    np.testing.assert_allclose(
        np.gradient(ref[:, 0], times)[1:-1], ref[1:-1, 1], atol=1e-7
    )
    np.testing.assert_allclose(
        trajectory(plan, [plan.return_start + plan.duration, plan.end]), 0, atol=1e-12
    )
    assert plan.duration >= plan.requested_duration
    assert make_plan(angle, requested_duration=30).duration == 30


def test_invalid_plans():
    for kw in [
        dict(angle_deg=0),
        dict(angle_deg=180),
        dict(max_acceleration=0),
        dict(max_rate=-1),
        dict(requested_duration=float("nan")),
        dict(settle=0.5),
        dict(hz=0),
    ]:
        with pytest.raises(ValueError):
            make_plan(**kw)


def test_score_requires_both_destinations_and_settling():
    plan = make_plan()
    t = np.arange(1, round(plan.end * plan.hz) + 1) / plan.hz
    ref = trajectory(plan, t)
    trace = np.zeros((len(t), 16))
    trace[:, 0] = t
    trace[:, 3] = ref[:, 0]
    trace[:, 6] = ref[:, 1]
    trace[:, 7] = trace[:, -4] = 10
    assert score(plan, trace)["passed"]
    # Ending at zero alone must not pass a missed outbound destination.
    trace[:, 3] = trace[:, 6] = 0
    assert not score(plan, trace)["passed"]
    trace[:, 3] = ref[:, 0]
    trace[-1, 6] = 0.06
    assert not score(plan, trace)["passed"]
