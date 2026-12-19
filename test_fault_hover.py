import numpy as np

from fault_hover import MAX, MIN, RUNS, allocate, study
from navigation import MIX
from resilience import simulate


def test_saturation_preserves_lift_roll_pitch_when_possible():
    eta = np.array([[0.25, 1.0, 1.0, 1.0]])
    target = np.full((1, 4), 9.81 / 4)
    command = allocate(target, eta)
    assert np.all((command >= MIN) & (command <= MAX))
    actual = (command * eta) @ MIX
    np.testing.assert_allclose(actual[:, :3], (target @ MIX)[:, :3], atol=1e-12)
    assert abs(actual[0, 3]) > 0


def test_observer_and_matched_flights():
    rows, tracks, telemetry = study(2, 47)
    _, baseline = simulate(2, 47)

    def case(name):
        i = list(RUNS).index(name) * 2
        return slice(i, i + 2)

    np.testing.assert_allclose(tracks[:, case("half_fixed")], baseline[:, 16:18])
    np.testing.assert_allclose(tracks[:, case("monitor")], tracks[:, case("healthy")])
    np.testing.assert_allclose(
        tracks[:80, case("half_auto")], tracks[:80, case("half_fixed")]
    )
    assert np.all(telemetry[:82, case("delay250"), 0] == 1)
    assert all(r["actual_motor"] == r["detected_motor"] for r in rows)
    assert all(r["passed"] for r in rows[case("half_auto")])
    assert all(not r["passed"] for r in rows[case("loss_auto")])
