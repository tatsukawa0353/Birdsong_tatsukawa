"""Issue28 boundary memory checks, stock-update parity and six native smokes."""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import unittest
import numpy as np
import torch
from stable_baselines3.common.logger import Logger
from Deeplearning.tests.test_issue27g import Synthetic as OriginalSynthetic
from Deeplearning.issue28_data import OUT,LOW,HIGH,CONFIG,CONTROLS,hashes,folder,load_checkpoint
from Deeplearning.issue28_env import CaseBEnv,episode
from Deeplearning.issue28_training import run_one
from Deeplearning.issue28_prepare import protocol
from Deeplearning.issue27g_agent import make_agent,geometry,effective
from Deeplearning.issue14 import learner_signature
from Deeplearning.issue15_analysis import write_json

class Synthetic(OriginalSynthetic):
    def __init__(self,dim):
        super().__init__(dim);self.domain_low=LOW.copy();self.domain_high=HIGH.copy();self.fixed_controls=CONTROLS['C3']

def smoke_replay(dim,method):
    torch.set_num_threads(1);output=OUT/'preflight/smoke';summary=run_one('C3',dim,method,0,output)
    assert summary['status']=='complete',summary
    assert summary['training']['episodes']==128 and summary['independent_policy_evaluations']==2
    path=folder('C3',dim,method,0,output);env=CaseBEnv('C3',dim,record_moments=True)
    try:
        for role in ('final','selected','posthoc'):
            agent,meta=load_checkpoint(path/f'{role}.pt','C3',dim,method,0);metrics,values=episode(env,agent=agent)
            assert metrics['weighted_loss']==summary[role]['weighted_loss']
            with np.load(path/f'{role}.npz') as z:
                for key in ('audio','actions','physical_controls','state_end_blocks','motion_mean','motion_std'):
                    np.testing.assert_array_equal(z[key],values[key])
        with np.load(path/'training_best.npz') as z:
            metrics,values=episode(env,action=z['actions'][0]);np.testing.assert_array_equal(z['audio'],values['audio'])
            assert metrics['weighted_loss']==summary['training_best']['weighted_loss']
    finally:env.close()
    return dict(dim=dim,method=method,passed=True,native_sounds=134,training=128,evaluations=2,replays=4,
                optimizer_steps=summary['optimizer_steps'])

class Preflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_01_mappings_and_seed_initialization(self):
        initial=[];memory=[];c=CONTROLS['C3']
        for dim in (3,4):
            env=CaseBEnv('C3',dim)
            try:
                obs,_=env.reset(seed=0);np.testing.assert_array_equal(obs,[-1,0,0,0,0,0,0,0])
                np.testing.assert_array_equal(env.decode(env.encode(c)),c)
                for a in (np.full(dim,-1.),np.zeros(dim),np.ones(dim),env.encode(c)):
                    physical=env.decode(a);env.model.set_controls(physical);s=env.check()
                    np.testing.assert_array_equal([s[k] for k in ('epsilon_l','epsilon_r','ps_l','f0_l','f0_r')],physical)
                    np.testing.assert_allclose(env.encode(physical),a,rtol=0,atol=1e-15)
                    if dim==3:self.assertEqual(s['epsilon_r'],1.2e8)
                    memory.append(dict(dim=dim,action=a.tolist(),controls=physical.tolist(),native=s))
                for method in ('SAC','TD3','PPO'):
                    values=[]
                    for seed in (0,1,2):
                        agent=make_agent(method,seed,env,CONFIG);net=geometry(agent,method);actual=effective(agent,method)
                        assert all(g['eps']==(1e-5 if method=='PPO' else 1e-8) for groups in actual['optimizer_groups'].values() for g in groups)
                        values.append(learner_signature(agent)['policy_sha256'])
                    self.assertEqual(len(set(values)),3)
                    initial.append(dict(dim=dim,method=method,seed_policy_hashes=values,geometry=net,effective=actual))
            finally:env.close()
        write_json(OUT/'preflight/initialization.json',dict(passed=True,native_sounds=0,cases=initial,memory=memory))

    def test_02_stock_update_parity(self):
        checks=[]
        for dim in (3,4):
            for method in ('SAC','TD3','PPO'):
                signatures=[]
                for audited in (False,True):
                    env=Synthetic(dim)
                    try:
                        agent=make_agent(method,0,env,CONFIG,audited=audited);agent.set_logger(Logger(None,[]));agent.learn(128)
                        signatures.append(learner_signature(agent));geometry(agent,method)
                        if audited:self.assertEqual(agent.transition_checks,128)
                    finally:env.close()
                self.assertEqual(signatures[0],signatures[1],(dim,method))
                checks.append(dict(dim=dim,method=method,stock_and_observed_identical=True))
        write_json(OUT/'preflight/stock_parity.json',dict(passed=True,synthetic_episodes=1536,native_sounds=0,checks=checks))

    def test_03_six_native_smokes(self):
        smoke=OUT/'preflight/smoke';smoke.mkdir(exist_ok=False)
        write_json(smoke/'manifest.json',protocol(dict(CONFIG,episodes=128)))
        result=[]
        with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(smoke_replay,dim,method) for dim in (3,4) for method in ('SAC','TD3','PPO')]
            for future in as_completed(futures):result.append(future.result())
        self.assertEqual(len(result),6)
        write_json(OUT/'preflight/smoke_audit.json',dict(passed=True,native_sounds=804,training=768,evaluations=12,replays=24,runs=result))

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Preflight)
    result=unittest.TextTestRunner(verbosity=2,failfast=True).run(suite)
    if result.wasSuccessful():write_json(OUT/'preflight/tests.json',dict(passed=True,tests=result.testsRun,source_sha256=hashes(),
        synthetic_episodes=1536,native_smoke_sounds=804,smoke_runs=json.loads((OUT/'preflight/smoke_audit.json').read_text())['runs'],
        reuse='Direct reuse of Issue27 audited agent and stock SB3 updates; new domain mapping, memory/parity checks and six128-step native smokes. No old preflight regenerated.'))
    raise SystemExit(0 if result.wasSuccessful() else 1)
