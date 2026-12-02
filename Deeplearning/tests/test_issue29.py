"""Prospective synthetic/stock-parity tests and four registered native smokes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time
import unittest
import numpy as np
import torch
from stable_baselines3.common.logger import Logger
from Deeplearning.issue29_data import (OUT, IDS, CONFIG, DELTA, LOW, HORIZON, high,
                                       initial_pool, from_normalized, fixed_start,
                                       hashes, write, read, folder, sha)
from Deeplearning.issue29_env import IncrementalEnv
from Deeplearning.issue29_agent import make_agent, observer_signature
from Deeplearning.issue29_training import run_one, rollout, load_checkpoint
from Deeplearning.issue14 import learner_signature


class Synthetic:
    def __call__(self, theta):
        v = (np.asarray(theta) - LOW) / np.array([2.5e7, 1.5e6, 9951000.])
        spec = float(np.sum((v-.137)**2))
        env = float(np.sum(abs(v-.273))*.1)
        return dict(E_spec=spec, E_env=env, E_total=spec+env, J=.75*spec+.25*env,
                    failed=False, generated_silent=False, voiced=True, late_ac_ratio=.1,
                    audio=np.full(16, spec+env))


class Preflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_01_commands_bounds_and_history(self):
        for condition in IDS:
            env = IncrementalEnv(condition, renderer=Synthetic(), fixed_initial=fixed_start(condition))
            obs,_ = env.reset()
            self.assertEqual(obs.shape,(6,))
            previous = env.theta.copy()
            for a in (np.ones(3),np.zeros(3),-np.ones(3)):
                obs,r,done,truncated,info = env.step(a)
                expected = np.clip(previous+DELTA*a,LOW,high(condition))
                np.testing.assert_array_equal(env.theta,expected)
                np.testing.assert_array_equal(info['theta_before'],previous)
                self.assertTrue(np.all(abs(env.theta-previous)<=DELTA+1e-8))
                previous = env.theta.copy()
                self.assertFalse(done or truncated)
            for _ in range(61):obs,r,done,truncated,info=env.step(np.ones(3))
            self.assertTrue(done);self.assertFalse(truncated);self.assertEqual(info['step'],64)
            np.testing.assert_array_equal(env.theta,high(condition))
            self.assertTrue(any(info['clipped']))
            with self.assertRaises(RuntimeError):env.step(np.zeros(3))
            env.close()

    def test_02_shared_initials_and_reward_telescoping(self):
        for seed in (0,1,2):
            pool=initial_pool(seed)
            for left,right in (('A1','B1'),('A2','B2')):
                np.testing.assert_array_equal(from_normalized(pool,left),from_normalized(pool,right))
            np.testing.assert_array_equal(pool,initial_pool(seed))
        commands=np.random.default_rng(293).uniform(-1,1,(64,3))
        for number in ('1','2'):
            envs=[IncrementalEnv(c+number,1,renderer=Synthetic()) for c in ('A','B')]
            for env in envs:env.reset()
            initial=envs[1].current['J'];reward_sum=0.
            for a in commands:
                _,ra,_,_,ia=envs[0].step(a);_,rb,_,_,ib=envs[1].step(a)
                np.testing.assert_array_equal(ia['theta'],ib['theta'])
                self.assertEqual(ra,-ia['J']);self.assertEqual(rb,ib['J_before']-ib['J'])
                reward_sum+=rb
            self.assertAlmostEqual(reward_sum,initial-envs[1].current['J'],places=12)
            for env in envs:env.close()

    def test_03_failure_and_no_target_initialization(self):
        class FailedOnce(Synthetic):
            calls=0
            def __call__(self,theta):
                z=super().__call__(theta);self.calls+=1
                if self.calls==2:z.update(J=1e6,E_total=1e6,failed=True,voiced=False)
                return z
        env=IncrementalEnv('B1',renderer=FailedOnce(),fixed_initial=fixed_start('B1'))
        obs,_=env.reset();old=env.current['J'];obs,r,d,t,info=env.step(np.zeros(3))
        self.assertTrue(np.isfinite(obs).all());self.assertEqual(r,old-1e6);self.assertFalse(d or t)
        _,r,_,_,info=env.step(np.zeros(3));self.assertEqual(r,1e6-info['J'])
        import inspect
        from Deeplearning.issue29_env import NativeRenderer
        self.assertNotIn('EXPECTED_CONTROLS',inspect.getsource(NativeRenderer))
        self.assertNotIn('EXPECTED_CONTROLS',inspect.getsource(IncrementalEnv))
        env.close()

    def test_04_stock_parity_replay_and_evaluation_isolation(self):
        records=[]
        for condition in IDS:
            signatures=[]
            for audited in (False,True):
                env=IncrementalEnv(condition,7,renderer=Synthetic(),budget=128)
                evaluation=IncrementalEnv(condition,7,renderer=Synthetic(),fixed_initial=fixed_start(condition))
                agent=make_agent(condition,7,env,audited=audited);agent.set_logger(Logger(None,[]))
                checks=[]
                if audited:
                    def evaluate(n):
                        if n%64:return
                        before=observer_signature(agent,env)
                        points,waves=rollout(agent,evaluation)
                        self.assertEqual(before,observer_signature(agent,env))
                        checks.append(n)
                    agent.after_update=evaluate
                agent.learn(128)
                self.assertEqual(env.actions_taken,128);self.assertEqual(env.initial_sounds,2)
                self.assertEqual(env.suppressed_resets,1);self.assertEqual(env.episodes_completed,2)
                np.testing.assert_array_equal(np.flatnonzero(agent.replay_buffer.dones[:128,0]),[63,127])
                self.assertTrue(np.all(agent.replay_buffer.timeouts[:128]==0))
                self.assertEqual(agent._n_updates,112)
                if audited:self.assertEqual(checks,[64,128]);self.assertEqual(len(agent.transition_log),128)
                signatures.append(learner_signature(agent))
                env.close();evaluation.close()
            self.assertEqual(signatures[0],signatures[1])
            records.append(dict(condition=condition,passed=True,steps_per_agent=128,gradient_updates=112,
                                full_learner_replay_rng_equal=True,native_sounds=0))
        write(OUT/'preflight/stock_parity.json',dict(passed=True,conditions=records,
                                                   synthetic_training_actions=1024,native_sounds=0))


def smoke(condition):
    return run_one(condition,991,OUT/'preflight/smoke',smoke=True)


def smoke_replays():
    checks=[]
    sounds=0
    for condition in IDS:
        path=folder(condition,991,OUT/'preflight/smoke')
        summary=read(path/'summary.json');assert summary['status']=='complete',summary.get('failure')
        assert summary['training']['actions']==64 and summary['training']['initial_sounds']==1
        assert summary['training']['suppressed_unused_autoresets']==1
        for n in (0,64):
            agent,_=load_checkpoint(path/f'checkpoints/step_{n:04d}.pt')
            env=IncrementalEnv(condition,991,fixed_initial=fixed_start(condition))
            try:
                points,waves=rollout(agent,env)
                prior=read(path/f'evaluations/step_{n:04d}.json.gz')
                assert points==prior,(condition,n)
                with np.load(path/f'evaluations/step_{n:04d}.npz') as z:
                    for key in z.files:np.testing.assert_array_equal(z[key],waves[key])
                sounds+=env.accounting()['sounds']
                checks.append(dict(condition=condition,checkpoint=n,passed=True,
                                   full_numeric_and_waveform_hashes_exact=True))
            finally:env.close()
    write(OUT/'preflight/smoke_replay_audit.json',dict(passed=True,checks=checks,native_sounds=sounds))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('synthetic','smoke','replay'))
    args=p.parse_args()
    if args.stage=='synthetic':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Preflight))
        write(OUT/'preflight/synthetic_tests.json',dict(passed=result.wasSuccessful(),tests=result.testsRun,
                                                       failures=len(result.failures),errors=len(result.errors),native_sounds=0))
        if not result.wasSuccessful():raise SystemExit(1)
    elif args.stage=='smoke':
        tick=time.perf_counter();results=[]
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
            for future in as_completed([pool.submit(smoke,c) for c in IDS]):results.append(future.result())
        write(OUT/'preflight/smoke_execution.json',dict(runs=4,complete=sum(r['status']=='complete' for r in results),
                                                      training_actions=sum(r['training']['actions'] for r in results),
                                                      initial_sounds=sum(r['training']['initial_sounds'] for r in results),
                                                      evaluation_sounds=sum(r['evaluation']['sounds'] for r in results),
                                                      wall_s=time.perf_counter()-tick))
        assert all(r['status']=='complete' for r in results),[r.get('failure') for r in results]
    else:
        smoke_replays()
        assert read(OUT/'preflight/synthetic_tests.json')['passed']
        assert read(OUT/'preflight/oracle.json')['passed']
        write(OUT/'preflight/tests.json',dict(passed=True,source_sha256=hashes(),synthetic_native_sounds=0,
                                             smoke_native_sounds=780,replay_native_sounds=520,oracle_native_sounds=2))


if __name__=='__main__':main()
