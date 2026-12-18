"""Mapping/non-leakage, exact baseline prefix and8 native smoke checks."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
import unittest
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger
from Deeplearning.issue30_data import (ROOT,OUT,BASE,TARGETS,CONFIG,LOW,HIGH,read,write,hashes,folder)
from Deeplearning.issue30_env import MapTargetEnv
from Deeplearning.issue30_training import run_one,load_checkpoint
from Deeplearning.constant020_env import episode
from Deeplearning.issue21_training import make_agent
from Deeplearning.issue22_data import target_data as old_target_data
from Deeplearning.issue17_artifacts import read_record
from Deeplearning.issue14 import learner_signature


class Mapping(unittest.TestCase):
    def test_boundary_and_no_goal_input(self):
        initial=[]
        for t,c in TARGETS.items():
            env=MapTargetEnv(t)
            try:
                obs,_=env.reset(seed=0);np.testing.assert_array_equal(obs,[-1,0,0,0,0,0,0,0])
                self.assertEqual(env.action_space.shape,(3,));self.assertEqual(env.observation_space.shape,(8,))
                for a in [np.full(3,-1.),np.zeros(3),np.full(3,1.),env.encode(c)]:
                    d=env.decode(a);np.testing.assert_allclose(env.encode(d),a,rtol=0,atol=1e-15)
                    self.assertEqual(d[1],3.5e7);self.assertEqual(d[4],49000)
                    self.assertTrue(np.all(d[[0,2,3]]>=LOW) and np.all(d[[0,2,3]]<=HIGH))
                self.assertEqual(env.encode(c)[2],-1.)
                if t=='T4':self.assertEqual(env.encode(c)[1],1.)
                before=env.decode([.123,-.456,.789]);replacement=env.fixed_controls.copy();replacement[[0,2,3]]=[2.5e7,2.5e6,800000.]
                env.fixed_controls=replacement;np.testing.assert_array_equal(env.decode([.123,-.456,.789]),before)
                for seed in (0,1,2):
                    a=make_agent('SAC',128,seed,env,CONFIG);assert a.replay_buffer.size()==0
                    prior=read(BASE/f'runs/lambda_0p75/seed_{seed}/summary.json')
                    assert learner_signature(a)['policy_sha256']==prior['initial']['learner_before']['policy_sha256']
                    initial.append(dict(target=t,seed=seed,initial_policy_sha256=learner_signature(a)['policy_sha256'],empty_replay=True))
            finally:env.close()
        write(OUT/'preflight/mapping.json',dict(passed=True,checks=initial,native_sounds=0))


def baseline_prefix():
    """130 native sounds, no registered Target/run is trained here."""
    torch.set_num_threads(1);env=MapTargetEnv('baseline_diagnostic',diagnostic_inputs=old_target_data())
    ev=MapTargetEnv('baseline_diagnostic',diagnostic_inputs=old_target_data())
    agent=make_agent('SAC',128,0,env,CONFIG);agent.set_logger(Logger(None,[]))
    prior=read_record(BASE/'runs/lambda_0p75/seed_0/training_trace.json')
    curve=read_record(BASE/'runs/lambda_0p75/seed_0/curve.json');count=0
    try:
        for n in (0,):
            m,v=episode(ev,agent=agent);assert m['weighted_loss']==curve[0]['weighted_loss']
        class Check(BaseCallback):
            def _on_step(self):
                nonlocal count
                info=self.locals['infos'][0];old=prior[self.num_timesteps-1]
                assert info['weighted_loss']==old['weighted_loss'] and info['acoustic_error']==old['acoustic_error']
                np.testing.assert_array_equal(info['applied_action'],old['action'])
                np.testing.assert_array_equal(info['applied_controls'],old['physical_controls'])
                count+=1;return True
        agent.learn(128,callback=Check());m,v=episode(ev,agent=agent)
        p=next(x for x in curve if x['episodes']==128);assert m['weighted_loss']==p['weighted_loss']
        actual=learner_signature(agent);expected=p['learner_before']
        for key in ('policy_sha256','optimizer_sha256','replay_buffer','rng_sha256','entropy_sha256'):
            assert actual[key]==expected[key],key
        write(OUT/'preflight/baseline_prefix.json',dict(passed=True,training_rows_exact=count,actor_points_exact=2,
                                                       full_learner_replay_rng_exact=True,native_sounds=130,registered_research_runs=0))
    finally:env.close();ev.close()


def smoke(t):return run_one(t,0,OUT/'preflight/smoke',smoke=True)


def replay_smokes():
    results=[];sounds=0
    for t in TARGETS:
        path=folder(t,0,OUT/'preflight/smoke');s=read(path/'summary.json');assert s['status']=='complete',s.get('failure')
        env=MapTargetEnv(t)
        try:
            for role in ('final','selected','posthoc','training_best'):
                if role=='training_best':
                    a=s[role]['action'];m,v=episode(env,action=a)
                else:
                    agent,_=load_checkpoint(path/f'{role}.pt');m,v=episode(env,agent=agent)
                with np.load(path/f'{role}.npz') as z:
                    for key in ('audio','actions','physical_controls'):np.testing.assert_array_equal(z[key],v[key])
                assert m['weighted_loss']==s[role]['weighted_loss'] and m['acoustic_error']==s[role]['acoustic_error']
                sounds+=1;results.append(dict(target=t,role=role,passed=True))
        finally:env.close()
    write(OUT/'preflight/smoke_replays.json',dict(passed=True,results=results,native_sounds=sounds))


if __name__=='__main__':
    torch.set_num_threads(1)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('mapping','baseline','smoke','replay'));a=p.parse_args()
    if a.stage=='mapping':
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Mapping))
        if not result.wasSuccessful():raise SystemExit(1)
    elif a.stage=='baseline':baseline_prefix()
    elif a.stage=='smoke':
        with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('spawn')) as pool:
            results=[f.result() for f in as_completed([pool.submit(smoke,t) for t in TARGETS])]
        write(OUT/'preflight/smoke_execution.json',dict(runs=8,complete=sum(r['status']=='complete' for r in results),
                                                      training_sounds=sum(r['training']['episodes'] for r in results),
                                                      evaluation_sounds=sum(r['evaluation']['episodes'] for r in results)))
        assert all(r['status']=='complete' for r in results)
    else:
        replay_smokes()
        assert read(OUT/'preflight/mapping.json')['passed'] and read(OUT/'preflight/baseline_prefix.json')['passed']
        write(OUT/'preflight/tests.json',dict(passed=True,source_sha256=hashes(),native_sounds=690,registered_runs=0))
