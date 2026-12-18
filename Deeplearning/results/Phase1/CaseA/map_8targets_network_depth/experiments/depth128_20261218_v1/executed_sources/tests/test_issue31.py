"""Check the scientific intervention and non-leakage before native smokes."""
import json
import unittest
import numpy as np
import torch
from Deeplearning.issue31_data import (OUT, DEPTHS, TARGETS, SEEDS, LOW, HIGH, config,
                                      folder, hashes, write)
from Deeplearning.issue31_training import make_agent, network_geometry, run_one
from Deeplearning.issue30_env import MapTargetEnv
from Deeplearning.issue14 import learner_signature, effective_hyperparameters
from Deeplearning.issue30_data import read


class DepthProtocol(unittest.TestCase):
    def test_only_depth_changes_and_actual_networks(self):
        env = MapTargetEnv('T6')
        try:
            counts = []
            for d in DEPTHS:
                self.assertEqual(dict(config(d), net_arch=[128, 128]), config(2))
                for seed in SEEDS:
                    agent = make_agent(d, seed, env)
                    g = network_geometry(agent, d)
                    base = read(folder(2, 'T6', seed) / 'summary.json')
                    effective = json.loads(json.dumps(effective_hyperparameters(agent)))
                    self.assertEqual(dict(effective, net_arch=[128, 128]), base['effective_hyperparameters'])
                    self.assertEqual(agent.replay_buffer.size(), 0)
                    if d == 2:
                        self.assertEqual(learner_signature(agent)['policy_sha256'],
                                         base['initial']['learner_before']['policy_sha256'])
                counts.append((g['actor_parameters'], g['critic_parameters']))
            self.assertEqual(counts[1][0] - counts[0][0], 128 * 129)
            self.assertEqual(counts[1][1] - counts[0][1], 2 * 128 * 129)
            self.assertEqual(counts[2][0] - counts[1][0], 128 * 129)
            self.assertEqual(counts[2][1] - counts[1][1], 2 * 128 * 129)
        finally:
            env.close()

    def test_all_target_mappings_no_goal_or_truth_input(self):
        for t, truth in TARGETS.items():
            env = MapTargetEnv(t)
            try:
                obs, _ = env.reset(seed=0)
                np.testing.assert_array_equal(obs, [-1, 0, 0, 0, 0, 0, 0, 0])
                for a in (np.full(3, -1.), np.zeros(3), np.ones(3), env.encode(truth)):
                    c = env.decode(a)
                    np.testing.assert_allclose(env.encode(c), a, atol=1e-15, rtol=0)
                    self.assertTrue(np.all(c[[0, 2, 3]] >= LOW) and np.all(c[[0, 2, 3]] <= HIGH))
                    self.assertEqual(c[1], 35000000.)
                    self.assertEqual(c[4], 49000.)
                a = [.23, -.45, .67]
                original = env.decode(a)
                env.fixed_controls = env.fixed_controls.copy()
                env.fixed_controls[[0, 2, 3]] = HIGH
                np.testing.assert_array_equal(env.decode(a), original)
            finally:
                env.close()

    def test_baseline_cannot_be_retrained(self):
        with self.assertRaisesRegex(ValueError, 'must never be trained'):
            run_one(2, 'T1', 0)
        with self.assertRaises(ValueError):
            config(5)
        with self.assertRaises(ValueError):
            folder(3, 'T9', 0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DepthProtocol))
    write(OUT / 'preflight/unit_tests.json', dict(passed=result.wasSuccessful(), tests=result.testsRun,
                                               native_sounds=0, source_sha256=hashes()))
    if not result.wasSuccessful():
        raise SystemExit(1)
