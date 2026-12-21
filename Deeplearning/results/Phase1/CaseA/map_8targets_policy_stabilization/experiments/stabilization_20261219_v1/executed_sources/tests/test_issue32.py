"""Preflight: actual SAC warmup, no-goal mapping, native prefix and SIGTERM recovery."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import unittest
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger
from Deeplearning.issue32_data import (ROOT, OUT, BASE, WARMUPS, TARGETS, SEEDS, LOW, HIGH,
                                       folder, config, read, write, hashes, target_data)
from Deeplearning.issue32_training import make_agent, run_segment, load_inference
from Deeplearning.issue30_env import MapTargetEnv
from Deeplearning.issue14 import learner_signature
from Deeplearning.constant020_env import episode, account


class Bandit(gym.Env):
    def __init__(self):
        self.action_space = spaces.Box(-1, 1, (3,), np.float32)
        self.observation_space = spaces.Box(-1, 1, (8,), np.float32)
        self.actions = []
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.array([-1, 0, 0, 0, 0, 0, 0, 0], np.float32), {}
    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        return np.array([1, 0, 0, 0, 0, 0, 0, 0], np.float32), -float(np.square(action).sum()), True, False, {}


class Protocol(unittest.TestCase):
    def test_actual_warmup_and_replay(self):
        observations = []
        for warmup in WARMUPS:
            env = Bandit()
            try:
                agent = make_agent(warmup, 0, env)
                agent.set_logger(Logger(None, []))
                expected_space = spaces.Box(-1, 1, (3,), np.float32)
                expected_space.seed(0)
                expected = np.array([expected_space.sample() for _ in range(warmup)])
                counts = []
                class Observe(BaseCallback):
                    def _on_step(self):
                        counts.append((self.num_timesteps, self.model._n_updates))
                        return True
                agent.learn(warmup + 32, callback=Observe())
                np.testing.assert_allclose(np.asarray(env.actions[:warmup]), expected, rtol=0, atol=2e-7)
                self.assertTrue(all(n == 0 for t, n in counts if t <= warmup + 1))
                self.assertEqual(agent._n_updates, 32)
                self.assertEqual(agent.replay_buffer.size(), warmup + 32)
                np.testing.assert_array_equal(agent.replay_buffer.dones[:warmup + 32], 1)
                observations.append(dict(warmup=warmup, candidates=warmup + 32, updates=32, passed=True))
            finally:
                env.close()
        write(OUT / 'preflight/synthetic_warmup.json', dict(passed=True, conditions=observations, native_sounds=0))

    def test_mapping_all_targets_and_no_teacher_input(self):
        for target, controls in TARGETS.items():
            env = MapTargetEnv(target)
            try:
                obs, _ = env.reset(seed=0)
                np.testing.assert_array_equal(obs, [-1, 0, 0, 0, 0, 0, 0, 0])
                for action in (np.full(3, -1.), np.zeros(3), np.ones(3), env.encode(controls)):
                    decoded = env.decode(action)
                    np.testing.assert_allclose(env.encode(decoded), action, rtol=0, atol=1e-15)
                    self.assertTrue(np.all(decoded[[0, 2, 3]] >= LOW) and np.all(decoded[[0, 2, 3]] <= HIGH))
                original = env.decode([.23, -.45, .67])
                env.fixed_controls = env.fixed_controls.copy()
                env.fixed_controls[[0, 2, 3]] = HIGH
                np.testing.assert_array_equal(env.decode([.23, -.45, .67]), original)
            finally:
                env.close()


def one_smoke(warmup):
    return run_segment(warmup, 'T6', 0, 128 if warmup == 16 else 64,
        OUT / 'preflight/smoke', smoke=True, evaluation_every=64, horizon_points=(64, 128))


def resumed_smoke():
    first = run_segment(16, 'T6', 0, 128, OUT / 'preflight/recovery', smoke=True,
        evaluation_every=64, horizon_points=(64, 128), pause_at=32)
    assert first['status'] == 'paused' and first['step'] == 32
    second = run_segment(16, 'T6', 0, 128, OUT / 'preflight/recovery', smoke=True,
        evaluation_every=64, horizon_points=(64, 128))
    assert second['status'] == 'running' and second['step'] == 128
    return second


def native_smoke():
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(one_smoke, w) for w in WARMUPS] + [pool.submit(resumed_smoke)]
        summaries = [f.result() for f in futures]
    assert all(r['status'] == 'running' for r in summaries), summaries
    plain = folder(16, 'T6', 0, OUT / 'preflight/smoke')
    resumed = folder(16, 'T6', 0, OUT / 'preflight/recovery')
    a, b = read(plain / 'curve.json.gz'), read(resumed / 'curve.json.gz')
    assert a == b, 'SIGTERM recovery changed independent evaluations or full learner signature'
    assert read(plain / 'training_trace.json.gz') == read(resumed / 'training_trace.json.gz')
    prior_curve = read(BASE / 'runs/T6/seed_0/curve.json.gz')
    prior_trace = read(BASE / 'runs/T6/seed_0/training_trace.json.gz')
    for actual, prior in zip(read(plain / 'training_trace.json.gz'), prior_trace[:128]):
        for key in ('action', 'physical_controls', 'weighted_loss', 'acoustic_error', 'reward'):
            assert actual[key] == prior[key], key
    before = next(r for r in prior_curve if r['episodes'] == 128)
    assert a[-1]['learner_before'] == before['learner_before']
    assert a[-1]['weighted_loss'] == before['weighted_loss']
    checks, replay_sounds = [], 0
    for w in WARMUPS:
        path = folder(w, 'T6', 0, OUT / 'preflight/smoke')
        n = 128 if w == 16 else 64
        env = MapTargetEnv('T6')
        try:
            for role in ('final', 'selected'):
                agent, meta = load_inference(path / f'points/step_{n:05d}/{role}.pt')
                metrics, values = episode(env, agent=agent)
                saved = read(path / f'points/step_{n:05d}/metrics.json')[role]
                assert metrics['acoustic_error'] == saved['acoustic_error']
                assert metrics['weighted_loss'] == saved['weighted_loss']
                with np.load(path / f'points/step_{n:05d}/{role}.npz') as z:
                    for key in ('audio', 'actions', 'physical_controls'):
                        np.testing.assert_array_equal(values[key], z[key])
                replay_sounds += 1
                checks.append(dict(warmup=w, role=role, passed=True))
        finally:
            env.close()
    target, truth = target_data('T1')
    env = MapTargetEnv('T1')
    try:
        metrics, values = episode(env, action=env.encode(truth))
        np.testing.assert_array_equal(target, values['audio'])
        assert metrics['acoustic_error'] == metrics['weighted_loss'] == 0
    finally:
        env.close()
    training = sum(r['training']['episodes'] for r in summaries)
    evaluations = sum(r['evaluation']['episodes'] for r in summaries)
    write(OUT / 'preflight/smoke_audit.json', dict(passed=True, training_sounds=training,
        evaluation_sounds=evaluations, replay_sounds=replay_sounds, oracle_sounds=1,
        total_native_sounds=training + evaluations + replay_sounds + 1, native_replays=checks,
        exact_SIGTERM_recovery=True, prefix_128_actions_rewards_exact=True, prefix_128_full_learner_exact=True,
        synthetic_warmup_verified=read(OUT / 'preflight/synthetic_warmup.json')['passed'],
        source_sha256=hashes()))


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('unit', 'smoke'))
    args = parser.parse_args()
    if args.stage == 'unit':
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Protocol))
        write(OUT / 'preflight/unit_tests.json', dict(passed=result.wasSuccessful(), tests=result.testsRun,
                                                  native_sounds=0, source_sha256=hashes()))
        if not result.wasSuccessful():
            raise SystemExit(1)
    else:
        native_smoke()
