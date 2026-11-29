from pathlib import Path
import numpy as np
from altitude_control import feedback, throttle_for_force


def test_height_feedback_direction_and_anti_windup():
    assert feedback(9.9, 0, 0, 1 / 300)[0] > 0
    assert feedback(10.1, 0, 0, 1 / 300)[0] < 0
    assert feedback(10, 1, 0, 1 / 300)[0] < 0
    assert feedback(10, -1, 0, 1 / 300)[0] > 0
    assert feedback(10, 0, 0, 1 / 300) == (0, 0)
    integral = 0.0
    for _ in range(10000):
        acceleration, integral = feedback(0, 0, integral, 1 / 300)
    assert acceleration == 4 and integral == 0
    _, integral = feedback(10.1, 0, 2.0, 1 / 300)
    assert integral < 2


def test_motor_curve_inversion_reconstructs_equal_motor_thrust():
    path = Path(__file__).resolve().parents[1] / "vendor/drone/motor_thrust_curve.csv"
    pwm, thrust, _, rpm = np.loadtxt(path, delimiter=",", skiprows=1).T
    k = np.linalg.lstsq(rpm[:, None] ** 2, thrust, rcond=None)[0][0]
    for force in np.linspace(1.0, 33.0, 200):
        throttle = throttle_for_force(force, k, pwm, rpm, 1152, 1857.5, 0.65)
        actuator = (-0.35 + np.sqrt(0.35**2 + 4 * 0.65 * throttle)) / (2 * 0.65)
        actual_rpm = np.interp(1152 + actuator * (1857.5 - 1152), pwm, rpm)
        np.testing.assert_allclose(4 * k * actual_rpm**2, force, rtol=1e-12)
        assert 0 < throttle < 1
    assert throttle_for_force(-1, k, pwm, rpm, 1152, 1857.5, 0.65) == 0
    assert throttle_for_force(1e6, k, pwm, rpm, 1152, 1857.5, 0.65) == 1
