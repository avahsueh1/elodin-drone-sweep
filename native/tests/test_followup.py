import experiment as ex
from followup import trace_runner, static_runner
from mixer_diagnostics import decode_pwm, allocation
import numpy as np
import params


def test_observation_does_not_change_flight():
    inputs = ex.trial_inputs(np.ones(2), np.ones(2), np.arange(2), 20261129)
    sim = ex.build("after", "yaw_stress")
    final, trace = trace_runner(sim, 360)(*inputs)
    original = ex.make_runner(sim, 360)(*inputs)
    assert trace.shape == (2, 360, 20)
    for a, b in zip(final, original):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def test_source_mixer_preserves_rp_at_expense_of_yaw():
    matrix = ex.configure().frame.motor_matrix
    inputs = np.array([[0.2, 0.1, 0.8, 0.2], [0.2, 0.1, -0.8, 0.2], [0.2, 0.1, 0, 0.2]])
    outputs = []
    for fixed in [False, True]:
        pwm = np.asarray(static_runner(fixed)(inputs))
        linear = decode_pwm(pwm, params.MOT_PWM_THST_MIN, params.MOT_PWM_THST_MAX)
        expected, _, _, _ = allocation(inputs, fixed, matrix)
        np.testing.assert_allclose(linear, expected, atol=1e-12)
        outputs.append(linear @ np.linalg.pinv(matrix))
    before, after = outputs
    np.testing.assert_allclose(after[:, :2], inputs[:, :2], atol=1e-12)
    assert np.all(before[:2, 0] < inputs[:2, 0])
    assert np.all(abs(after[:2, 2]) < abs(before[:2, 2]))
    np.testing.assert_allclose(before[2], after[2], atol=1e-12)
