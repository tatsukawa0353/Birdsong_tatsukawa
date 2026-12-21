"""Read-only reuse audit, physical boundary checks, and actual SAC preflight."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import inspect
import multiprocessing
import json
import shutil
import torch
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.logger import Logger
from .issue35_data import *
from .issue35_training import (StudyEnv, make_agent, run_segment,load_full, actual_schedule,learner_signature)
from .issue35_capacity import audit as capacity_audit
from .issue14 import effective_hyperparameters
from .constant020_env import episode,account
from .model import LIBRARY,LOW as MODEL_LOW,BirdModel


def boundary_smoke():
    rows=[]
    tests=[(t,controls.copy()) for t,controls in TARGETS.items()]
    for e in (25e6,50e6):
        for p in (2.5e6,4e6):
            c=TARGETS['T1'].copy();c[0]=e;c[2]=p;tests.append(('T1',c))
    for i,(t,controls) in enumerate(tests):
        controls[3]=LOW_FE
        env=StudyEnv(t,'E2-low')
        try:
            a=env.encode(controls);m,v=episode(env,action=a)
            assert not m['failed'] and np.isfinite(v['audio']).all() and np.isfinite(env.model.state).all()
            np.testing.assert_allclose(m['applied_controls'],controls,rtol=1e-14,atol=1e-8)
            np.testing.assert_array_equal(env.model.controls,m['applied_controls'])
            assert m['applied_controls'][3]==LOW_FE
            from .issue19_data import save_audio
            path=OUT/f'preflight/boundary_audio/{i:02d}.npz';path.parent.mkdir(parents=True,exist_ok=True);save_audio(path,v)
            rows.append(dict(target=t,controls=m['applied_controls'],action=m['applied_action'],
                E_total=m['acoustic_error'],J=m['weighted_loss'],sustained=m['sustained_voiced'],
                failed=m['failed'],wave_path=str(path.relative_to(OUT)),wave_sha256=sha(path),accounting=account(env,0.)))
        finally:env.close()
    # Exercise the real numerical-failure handling without calling the integrator.
    env=StudyEnv('T1','E2-low')
    try:
        env.reset()
        def fail(_):raise FloatingPointError('synthetic numerical failure; no native call')
        env.model.advance=fail
        _,reward,terminal,truncated,info=env.step(np.zeros(3,dtype=np.float32))
        assert info['failed'] and reward==-1e6 and info['acoustic_error']==1e6 and terminal and not truncated
    finally:env.close()
    write(OUT/'preflight/physical_boundary_audit.json',dict(passed=True,physical_sounds=len(rows),rows=rows,
        all_finite=True,numerical_failure_penalty_preserved=True,synthetic_failure_native_calls=0,
        rationale='Model audit documents 49000 as protocol baseline. Native equation subtracts finite f0 additively; no singularity or physical positivity threshold at 49000. Scope only Case A left force 40000..800000; old Python LOW and model code unchanged. Finite smoke supports numerical admissibility, not biological validation.'))


def prepare():
    torch.set_num_threads(1)
    assert read(OLD/'final_audit.json')['passed']
    from .issue34_data import hashes as old_hashes
    old_manifest=read(OLD/'manifest.json')
    assert old_manifest['source_sha256']==old_hashes()
    assert old_manifest['settings']['E2']==e2_config('E2')
    # Prior oversized uncompressed CSV is retained locally; verify actual
    # compressed Git version against it, without altering either.
    raw=OLD/'candidate_scores.csv';z=OLD/'candidate_scores.csv.gz'
    digest=hashlib.sha256();size=0
    with gzip.open(z,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):digest.update(b);size+=len(b)
    if raw.exists():assert digest.hexdigest()==sha(raw) and size==raw.stat().st_size
    write(OUT/'preflight/previous_capacity_audit.json',dict(passed=True,compressed_path=str(z.relative_to(ROOT)),
        compressed_bytes=z.stat().st_size,uncompressed_bytes=size,uncompressed_sha256=digest.hexdigest(),
        local_raw_present=raw.exists(),local_raw_exact=raw.exists()))
    protected={}
    for p in (ROOT/'results').rglob('*'):
        if p.is_file() and PURPOSE not in p.parents and p!=ROOT/'results/README.md':
            protected[str(p.relative_to(ROOT))]=dict(sha256=sha(p),link=str(p.readlink()) if p.is_symlink() else None)
    write(OUT/'protected_before.json',protected)
    (OUT/'results_README_before.txt').write_bytes((ROOT/'results/README.md').read_bytes())
    baseline=[]
    for t in TARGETS:
        for seed in SEEDS:
            p=folder('E2',t,seed);s=read(p/'summary.json');cfg=read(p/'config.json')
            assert s['status']=='complete' and s['target_sha256']==sha(target_path(t))
            assert cfg['settings']==e2_config('E2')
            for name,h in s['artifact_sha256'].items():assert sha(p/name)==h
            env=StudyEnv(t,'E2-low')
            try:
                a=make_agent('E2-low',seed,env);a.get_env().reset()
                assert json.loads(json.dumps(effective_hyperparameters(a)))==s['effective_hyperparameters']
                assert learner_signature(a)['policy_sha256']==cfg['initial_policy_sha256']
                assert a.replay_buffer.size()==0 and not a.actor.optimizer.state and not a.critic.optimizer.state
            finally:env.close()
            baseline.append(dict(target=t,seed=seed,path=str(p.relative_to(ROOT)),summary_sha256=sha(p/'summary.json')))
    write(OUT/'reuse.json',dict(passed=True,E2=baseline,new_runs=24,reused_runs=24,
        prefix_reused=False,reason='Physical action mapping changes at the first trial',
        duplicate_check='Existing MAP8 #30-34 manifests have lower bound 49000; new condition E2-low not recorded. E2 result, Target, features and figures retained.'))
    for c in CONDITIONS:
        env=StudyEnv('T1',c)
        try:
            x=np.linspace(-1.,1.,1001);actions=np.column_stack([x,x,x]);p=transform(actions,c)
            assert p[0,2]==config(c)['f0_l_low'] and p[-1,2]==800000.
            np.testing.assert_array_equal(p[0,:2],[25e6,2.5e6]);np.testing.assert_array_equal(p[-1,:2],[50e6,4e6])
            assert np.all(np.diff(p,axis=0)>0)
            controls=np.tile(TARGETS['T1'],(len(x),1));controls[:,[0,2,3]]=p
            np.testing.assert_allclose(inverse(controls,c),actions,atol=2e-14)
            np.testing.assert_allclose(env.decode(env.encode(TARGETS['T1'])),TARGETS['T1'],rtol=1e-14)
            assert MODEL_LOW[3]==49000.
            if c=='E2-low':
                for bad in (39999.,800001.):
                    q=TARGETS['T1'].copy();q[3]=bad
                    try:env.model.set_controls(q)
                    except ValueError:pass
                    else:raise AssertionError('Out-of-bound value accepted')
        finally:env.close()
    write(OUT/'preflight/mapping_audit.json',dict(passed=True,target_action_E2=float(inverse(TARGETS['T1'],'E2')[2]),
        target_action_E2_low=float(inverse(TARGETS['T1'],'E2-low')[2]),endpoints_exact=True,monotonic=True,
        reciprocal=True,unchanged_other_axes=True,old_global_low=float(MODEL_LOW[3])))
    capacity_audit('preflight')
    boundary_smoke()
    m=dict(settings={c:config(c) for c in CONDITIONS},source_sha256=hashes(),
        native_library_sha256=sha(LIBRARY),plan_sha256=sha(OUT/'PLAN.md'),
        installed_SAC_source_sha256=sha(inspect.getfile(SAC)),target_sha256={t:sha(target_path(t)) for t in TARGETS},
        reuse_sha256=sha(OUT/'reuse.json'))
    write(OUT/'preflight/protocol.json',m)
    smoke=OUT/'preflight/smoke';c='E2-low'
    # Two independent short runs from fresh initial state; interrupt one after updates.
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        continuous=pool.submit(run_segment,c,'T1',0,264,smoke/'continuous',smoke=True,horizon_points=())
        interrupted=pool.submit(run_segment,c,'T1',0,264,smoke/'interrupted',smoke=True,horizon_points=(),pause_at=260)
        a,b=continuous.result(),interrupted.result()
    assert a['status']=='running' and b['status']=='paused'
    resumed=run_segment(c,'T1',0,264,smoke/'interrupted',smoke=True,horizon_points=())
    assert resumed['status']=='running'
    x=folder(c,'T1',0,smoke/'continuous');y=folder(c,'T1',0,smoke/'interrupted')
    for name in ('training_trace.json.gz','curve.json.gz','schedule_updates.json.gz'):assert read(x/name)==read(y/name)
    def state(p):return torch.load(p/read(p/'restart/latest.json')['file'],weights_only=False,map_location='cpu')
    assert state(x)['signature']==state(y)['signature'] and state(x)['effective_schedule']==state(y)['effective_schedule']
    original=read(folder('E2','T1',0)/'training_trace.json.gz')[:256]
    trace=read(x/'training_trace.json.gz')
    assert [r['action'] for r in original]==[r['action'] for r in trace[:256]]
    assert any(r['physical_controls'][3]!=q['physical_controls'][3] for r,q in zip(trace[:256],original))
    train,ev=StudyEnv('T1',c),StudyEnv('T1',c)
    try:
        agent=make_agent(c,0,train)
        pointer=read(x/'restart/latest.json');assert sha(x/pointer['file'])==pointer['sha256']
        load_full(x/pointer['file'],agent,train,ev)
        agent.set_logger(Logger(None,[]));observed=[];hooks=[]
        for label,opt in [('actor',agent.actor.optimizer),('critic',agent.critic.optimizer),('entropy',agent.ent_coef_optimizer)]:
            def hook(opt,args,kwargs,label=label):
                values=actual_schedule(agent);assert values==schedule(c,agent.num_timesteps)
                observed.append(dict(optimizer=label,trial=agent.num_timesteps,**values))
            hooks.append(opt.register_step_pre_hook(hook))
        for n in (0,256,2048,2049,2560,3072,4096):
            agent.num_timesteps=n;agent.train(gradient_steps=1,batch_size=32)
        assert len(observed)==21
        for h in hooks:h.remove()
    finally:train.close();ev.close()
    write(OUT/'preflight/schedule_audit.json',dict(passed=True,optimizer_calls=observed,native_sounds=0,
        disposable_gradient_updates=7,installed_SAC_source_sha256=sha(inspect.getfile(SAC))))
    write(OUT/'preflight/smoke_audit.json',dict(passed=True,native_training=528,native_evaluations=6,
        physical_boundary_sounds=12,total_native_sounds=546,exact_SIGTERM_restart=True,
        random_action_prefix_equal=True,physical_distribution_changed=True,independent_initialization=True))
    for name in m['source_sha256']:
        dst=OUT/'executed_sources'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
    m['preflight_passed']=True
    write(OUT/'manifest.json',m)
    print('Issue35 preflight passed; 24 E2 runs reused; new runs independent',flush=True)


if __name__=='__main__':prepare()
