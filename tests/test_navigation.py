import unittest
import numpy as np
from navigation import ALLOCATE, MIX, CASES, simulate


class NavigationTests(unittest.TestCase):
    def test_allocation(self):
        np.testing.assert_allclose(ALLOCATE @ MIX, np.eye(4), atol=1e-12)
        np.testing.assert_allclose(np.array([9.81, 0, 0, 0]) @ ALLOCATE, 9.81/4)

    def test_paired_trials_and_scoring(self):
        rows, trace = simulate(4, 17)
        groups = dict(zip(CASES, np.split(trace, len(CASES), axis=1)))
        np.testing.assert_array_equal(groups['free'][:30], groups['wind_free'][:30])
        np.testing.assert_array_equal(groups['hold'][:30], groups['wind'][:30])
        self.assertTrue(np.isfinite(trace).all())
        for i, row in enumerate(rows):
            radius = np.linalg.norm(trace[-50:, i, :2], axis=1).max()
            self.assertAlmostEqual(radius, row['final_5s_max_radius_m'])
            if row['case'] in ('hold', 'wind', 'gps'):
                self.assertTrue(row['passed'])
            if row['case'] == 'route':
                for axis in range(2):
                    self.assertGreater(trace[:, i, axis].max(), 2.4)
                self.assertEqual(row['waypoints'], 4)
                self.assertTrue(row['passed'])
