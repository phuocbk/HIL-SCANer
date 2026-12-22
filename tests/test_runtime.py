import json
import math
import unittest
import numpy as np

from agent.policy import Policy, ROOT
from agent.observation import path100, lidar_bins
from agent.route import ScenarioPolylineRoute


class RuntimeTests(unittest.TestCase):
    def test_reference_outputs_and_determinism(self):
        for model in ('hacf', 'hdsac', 'straight'):
            policy = Policy(model)
            with np.load(str(ROOT / 'models' / model / 'verification.npz'), allow_pickle=False) as data:
                for state, expected in zip(data['observations'], data['actions']):
                    actual = policy.act(state)
                    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
                    np.testing.assert_array_equal(actual, policy.act(state))
                    self.assertTrue(np.all(actual >= policy.low))
                    self.assertTrue(np.all(actual <= policy.high))

    def test_reject_invalid_observations(self):
        policy = Policy()
        for state in (np.zeros(443), np.zeros((1, 444)), np.full(444, np.nan), np.full(444, np.inf)):
            with self.assertRaises(ValueError):
                policy.act(state)

    def test_lidar_wrap_and_nearest_hit(self):
        values, valid = lidar_bins([-math.pi, math.pi, 0., float('nan')], [40., 8., 80., 1.])
        self.assertFalse(valid)
        self.assertAlmostEqual(float(values[0]), .1, places=6)
        self.assertEqual(values[120], 1.)
        self.assertEqual(np.sum(values < 1), 1)

    def test_route_and_observation_coordinate_order(self):
        route = ScenarioPolylineRoute('0,0;100,0')
        gap, _, angle, _, _ = route.live_values(0., 2., 0.)
        self.assertEqual(gap, -2.)
        self.assertEqual(angle, 0.)
        path = route.local_path_points(0., 2., 0., 100, 50.)
        np.testing.assert_array_equal(path[0], [.5, -2.])
        obs = path100(10., gap, angle, 0., np.ones(240), path)
        self.assertEqual(obs.shape, (444,))
        np.testing.assert_allclose(obs[:4], [.36, -.4, 0., 0.], atol=1e-7)
        np.testing.assert_allclose(obs[244:248], [.01, -.2, .02, -.2], atol=1e-7)


if __name__ == '__main__':
    unittest.main()
