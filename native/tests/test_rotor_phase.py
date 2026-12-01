import numpy as np
from rotor_phase import sample_pose, sample_rotors


def test_rpm_conversion_and_opposite_motor_pairs():
    t = np.array([0.0, 1.0])
    _, phase = sample_rotors(t, np.full((2, 4), 600.0), np.array([0.0, 0.25, 1.0]))
    np.testing.assert_allclose(phase[-1], [3600, 3600, -3600, -3600])
    np.testing.assert_allclose(phase[1], [900, 900, -900, -900])


def test_ramp_integral_and_no_phase_wrap_alias():
    t = np.array([0.0, 1.0, 2.0])
    rpm = np.repeat((t * 15000)[:, None], 4, axis=1)
    q = np.linspace(0, 2, 24001)
    speed, angle = sample_rotors(t, rpm, q)
    np.testing.assert_allclose(speed[:, 0], q * 15000)
    np.testing.assert_allclose(angle[:, 0], 45000 * q**2)
    np.testing.assert_allclose(
        np.diff(angle[:, 0]), 6 * (speed[:-1, 0] + speed[1:, 0]) / 2 / 12000, atol=1e-9
    )
    assert np.diff(angle[:, 0]).max() < 15.01


def test_pose_quaternion_sign_does_not_spin_body():
    pose = np.array([[0, 0, 0, 1, 0, 0, 10], [0, 0, 0, -1, 1, 0, 10]], dtype=float)
    result = sample_pose(np.array([0.0, 1.0]), pose, np.array([0.5]))
    np.testing.assert_allclose(result, [[0, 0, 0, 1, 0.5, 0, 10]])
