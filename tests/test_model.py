import unittest
import numpy as np
from model import advance_quaternion, motor_pwm, rotate, simulate, KT
from sweep import wilson


class PhysicsChecks(unittest.TestCase):
    def test_zero_command_motor_symmetry_and_bounds(self):
        pwm = motor_pwm(np.array([[0., 0., 0.], [100., -50., 30.]]))
        np.testing.assert_allclose(pwm[0], np.repeat(pwm[0,0], 4))
        self.assertTrue(np.all((pwm >= 1152) & (pwm <= 1857.5)))
        self.assertGreater(KT, 0)

    def test_rotation_and_constant_rate(self):
        q = np.array([[1., 0., 0., 0.]])
        for _ in range(1000):
            q = advance_quaternion(q, np.array([[0., 0., np.pi/2]]), .001)
        np.testing.assert_allclose(rotate(q, np.array([[1.,0.,0.]])), [[0.,1.,0.]], atol=1e-6)

    def test_repeatability_and_substep_convergence(self):
        args = ([1., 1.], [1., 1.], np.array([0,1]))
        a = simulate(*args, seconds=2)
        b = simulate(*args, seconds=2)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        c = simulate(*args, seconds=2, substeps=6)
        np.testing.assert_allclose(a['rate_rms'], c['rate_rms'], atol=.005)
        np.testing.assert_allclose(a['min_z'], c['min_z'], atol=.02)

    def test_zero_failure_does_not_mean_certainty(self):
        lo, hi = wilson(np.array([0,32]), 32)
        self.assertGreater(hi[0], .1)
        self.assertLess(lo[1], .9)


if __name__ == '__main__':
    unittest.main()
