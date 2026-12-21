"""Audit every preserved prefix, schedules at actual updates, and exact continuation."""
import inspect
import json
import shutil
import torch
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.logger import Logger
from .issue34_data import *
from .issue34_training import (make_agent,FactorEnv,restore_prefix,run_segment,
    actual_schedule,learner_signature)
from .model import LIBRARY
from .issue14 import effective_hyperparameters


def prepare():
    torch.set_num_threads(1)
    assert read(OLD/'final_audit.json')['passed']
    assert read(OLD/'manifest.json')['settings']['D']==old_config('D')
    from .issue33_data import hashes as old_hashes
    assert read(OLD/'manifest.json')['source_sha256']==old_hashes()
    protected={}
    for p in (ROOT/'results').rglob('*'):
        if p.is_file() and PURPOSE not in p.parents and p!=ROOT/'results/README.md':
            protected[str(p.relative_to(ROOT))]=dict(sha256=sha(p),link=str(p.readlink()) if p.is_symlink() else None)
    write(OUT/'protected_before.json',protected)
    (OUT/'results_README_before.txt').write_bytes((ROOT/'results/README.md').read_bytes())
    inventory=[]
    for t in TARGETS:
        for seed in SEEDS:
            old=folder('D',t,seed);s=read(old/'summary.json')
            assert s['status']=='complete' and s['target_sha256']==sha(target_path(t))
            assert read(old/'config.json')['settings']==old_config('D')
            for name,h in s['artifact_sha256'].items():assert sha(old/name)==h
            train,ev=FactorEnv(t,'D'),FactorEnv(t,'D')
            try:
                agent=make_agent('D',seed,train);agent.get_env().reset()
                assert json.loads(json.dumps(effective_hyperparameters(agent)))==s['effective_hyperparameters']
                assert learner_signature(agent)['policy_sha256']==read(old/'config.json')['initial_policy_sha256']
                state=restore_prefix(agent,train,ev,t,seed)
                inventory.append(dict(target=t,seed=seed,**state['prefix']))
            finally:train.close();ev.close()
    write(OUT/'prefix_inventory.json',dict(passed=True,prefixes=inventory,old_D_runs=24,
        branches=96,reused_candidates=96*PREFIX,reused_independent_evaluations=96*17,
        new_candidates=96*(BUDGET-PREFIX),new_independent_evaluations=96*16,
        source='Issue33 state_02048.pt retained in all 24 completed run manifests; complete learner signature matches curve at 2048'))
    # Actual optimizer steps at each schedule boundary using disposable copies of D Replay.
    # No environment steps and no change to the research snapshots.
    checks=[]
    for c in CONDITIONS:
        train,ev=FactorEnv('T1','D'),FactorEnv('T1','D')
        try:
            agent=make_agent(c,0,train);agent.get_env().reset()
            restore_prefix(agent,train,ev,'T1',0)
            agent.set_logger(Logger(None,[]))
            observed=[]
            hooks=[]
            for name,opt in [('actor',agent.actor.optimizer),('critic',agent.critic.optimizer),('entropy',agent.ent_coef_optimizer)]:
                def hook(opt,args,kwargs,name=name):
                    r=actual_schedule(agent)
                    assert r==schedule(c,agent.num_timesteps)
                    observed.append(dict(optimizer=name,trial=int(agent.num_timesteps),**r))
                hooks.append(opt.register_step_pre_hook(hook))
            for n in (0,256,2048,2049,2560,3072,4096):
                agent.num_timesteps=n
                # Deliberately invoke a gradient update from existing Replay at
                # these indices to test actual optimizer values (not a physical run).
                agent.train(gradient_steps=1,batch_size=32)
            assert len(observed)==21
            for h in hooks:h.remove()
            for key in ('target_entropy','actor_lr'):
                v=[schedule(c,n)[key] for n in range(4097)]
                assert all(a>=b for a,b in zip(v,v[1:]))
            checks.extend(dict(condition=c,**r) for r in observed)
        finally:train.close();ev.close()
    write(OUT/'preflight/schedule_audit.json',dict(passed=True,optimizer_calls=checks,
        native_sounds=0,disposable_gradient_updates=35,installed_SAC_source_sha256=sha(inspect.getfile(SAC)),
        target_entropy_used_in='SAC.train ent_coef_loss with log_prob + target_entropy',
        actual_actor_lr_applied_after_common_lr_update=True))
    m=dict(settings={c:config(c) for c in CONDITIONS},source_sha256=hashes(),
        native_library_sha256=sha(LIBRARY),plan_sha256=sha(OUT/'PLAN.md'),
        target_sha256={t:sha(target_path(t)) for t in TARGETS},prefix_inventory_sha256=sha(OUT/'prefix_inventory.json'),
        old_pool_sha256=sha(OLD/'critic_pool.json.gz'),installed_SAC_source_sha256=sha(inspect.getfile(SAC)))
    write(OUT/'preflight/protocol.json',m)
    smoke=OUT/'preflight/smoke'
    # Same D prefix, actual continuation under the unmodified schedule must
    # reproduce the already measured D trace. Evaluation at 2056 is smoke only.
    rows=[]
    for c in CONDITIONS:
        r=run_segment(c,'T1',0,2056,smoke/'continuous',smoke=True,evaluation_every=8,horizon_points=())
        assert r['status']=='running',r.get('failure')
        assert r['new_training_candidates']==8 and r['new_evaluations']==1
        rows.append(r)
    old=read(folder('D','T1',0)/'training_trace.json.gz')
    d=read(folder('D','T1',0,smoke/'continuous')/'training_trace.json.gz')
    assert d==old[:2056], 'Unchanged D continuation differs'
    paused=run_segment('L2','T1',0,2056,smoke/'interrupted',smoke=True,evaluation_every=8,horizon_points=(),pause_at=2052)
    assert paused['status']=='paused'
    resumed=run_segment('L2','T1',0,2056,smoke/'interrupted',smoke=True,evaluation_every=8,horizon_points=())
    assert resumed['status']=='running'
    x=folder('L2','T1',0,smoke/'continuous');y=folder('L2','T1',0,smoke/'interrupted')
    for n in ('training_trace.json.gz','curve.json.gz','schedule_updates.json.gz'):assert read(x/n)==read(y/n)
    def state(p):return torch.load(p/read(p/'restart/latest.json')['file'],weights_only=False,map_location='cpu')
    assert state(x)['signature']==state(y)['signature'] and state(x)['effective_schedule']==state(y)['effective_schedule']
    write(OUT/'preflight/smoke_audit.json',dict(passed=True,new_training_candidates=48,new_independent_evaluations=6,
        D_continuation_matches_existing_trace=True,all_conditions_executed=True,exact_L2_SIGTERM_restart=True,
        reused_prefixes_validated=24))
    for name in m['source_sha256']:
        dest=OUT/'executed_sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    m['preflight_passed']=True
    write(OUT/'manifest.json',m)
    print('Issue34 preflight passed; 24 exact prefixes reused',flush=True)


if __name__=='__main__':prepare()
