import csv
import json
import unittest
import numpy as np
from agent.policy import Policy, ROOT, sha256


class StraightLogTests(unittest.TestCase):
    def test_published_log_matches_recorded_observations_and_flags(self):
        folder = ROOT / 'logs' / 'straight'
        with open(str(folder / 'provenance.json'), encoding='utf-8') as handle:
            provenance = json.load(handle)
        for name, expected in provenance['exported_file_sha256'].items():
            self.assertEqual(sha256(folder / name), expected)
        with np.load(str(folder / 'recorded_transitions.npz'), allow_pickle=False) as data:
            stable = data['episode_id'] == 1
            self.assertEqual(int(stable.sum()), int(provenance['completed_episode_summary']['steps']))
            for key in ('collision', 'offroad', 'intervention'):
                self.assertFalse(np.any(data[key][stable]))
            self.assertTrue(data['goal_reached'][stable][-1])
            # Preserve the contrary evidence from the interrupted second episode.
            self.assertTrue(np.any(data['offroad'][~stable]))
            policy = Policy('straight')
            actual = np.stack([policy.act(state) for state in data['state']])
            np.testing.assert_allclose(actual, data['deterministic_actor_action'], atol=2e-5, rtol=2e-5)
            with open(str(folder / 'episode_001_straight.csv'), newline='', encoding='utf-8') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), int(stable.sum()))
            np.testing.assert_allclose([float(row['lane_gap_m']) for row in rows], data['state'][stable, 1] * 5,
                                       atol=1e-7)


if __name__ == '__main__':
    unittest.main()
