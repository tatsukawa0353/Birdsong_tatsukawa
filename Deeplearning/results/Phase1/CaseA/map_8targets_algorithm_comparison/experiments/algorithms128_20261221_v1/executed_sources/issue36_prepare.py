"""Preserve SAC baselines; verify effective algorithm settings and resumability."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import shutil
import torch
import numpy as np
from .issue36_data import *
from .issue36_training import (make_agent,geometry,effective,run_segment,load_full,expected_steps,FactorEnv)
from .issue36_capacity import audit as capacity_audit
from .model import LIBRARY


def prepare():
    torch.set_num_threads(1)
    assert read(OLD/'final_audit.json')['passed'] and read(ISSUE33/'final_audit.json')['passed']
    protected={}
    for p in (ROOT/'results').rglob('*'):
        if p.is_file() and PURPOSE not in p.parents and p!=ROOT/'results/README.md':
            protected[str(p.relative_to(ROOT))]=dict(sha256=sha(p),link=str(p.readlink()) if p.is_symlink() else None)
    write(OUT/'protected_before.json',protected)
    (OUT/'results_README_before.txt').write_bytes((ROOT/'results/README.md').read_bytes())
    baselines=[]
    for t in TARGETS:
        for s in SEEDS:
            d,e=(folder(c,t,s) for c in ('D','E2'))
            assert read(d/'training_trace.json.gz')[:2048]==read(e/'training_trace.json.gz')[:2048]
            assert read(d/'curve.json.gz')[:17]==read(e/'curve.json.gz')[:17]
            for c,p in [('D',d),('E2',e)]:
                z=read(p/'summary.json');assert z['status']=='complete' and z['target_sha256']==sha(target_path(t))
                for name,h in z['artifact_sha256'].items():assert sha(p/name)==h
                assert len(read(p/'curve.json.gz'))==33 and len(read(p/'training_trace.json.gz'))==4096
                baselines.append(dict(condition=c,target=t,seed=s,path=str(p.relative_to(ROOT)),summary_sha256=sha(p/'summary.json')))
    write(OUT/'reuse.json',dict(passed=True,SAC=baselines,D_E2_common_prefix_verified=24,
        new_runs=48,reused_runs=48,duplicate_search='MAP8 saved #30–35 conditions use SAC; no identical TD3/PPO mapping/reward/Target/budget run. CaseB #27/28 is prior settings only.'))
    prior=ROOT/'results/Phase1/CaseB/new_T3_C3_3d4d/preflight/smoke/runs/C3/3D'
    settings={}
    for c in NEW:
        env=FactorEnv('T1','D')
        try:
            a=make_agent(c,0,env);eff=effective(a,c);net=geometry(a,c)
            oldpath=prior/c/'seed_0/config.json';old=read(oldpath)['effective_hyperparameters']
            expected=dict(old,learning_starts=256) if c=='TD3' else old
            assert eff==expected,(c,eff,expected)
            if c=='TD3':
                np.testing.assert_array_equal(a.action_noise._mu,np.zeros(3));np.testing.assert_array_equal(a.action_noise._sigma,np.full(3,.1))
            else:
                assert a.policy.ortho_init and a.policy.log_std.shape==(3,) and not a.policy.squash_output
            settings[c]=dict(effective=eff,network=net,previous_config=str(oldpath.relative_to(ROOT)),
                previous_config_sha256=sha(oldpath),activation='ReLU',
                changes='learning_starts 16→256' if c=='TD3' else 'Tanh→ReLU to unify hidden activation; same other effective settings')
        finally:env.close()
    write(OUT/'preflight/effective_settings.json',settings)
    capacity_audit('preflight')
    m=dict(settings={c:config(c) for c in CONDITIONS},source_sha256=hashes(),native_library_sha256=sha(LIBRARY),
        installed_SB3_sha256=installed_hashes(),plan_sha256=sha(OUT/'PLAN.md'),
        target_sha256={t:sha(target_path(t)) for t in TARGETS},reuse_sha256=sha(OUT/'reuse.json'))
    write(OUT/'preflight/protocol.json',m)
    smoke=OUT/'preflight/smoke'
    endpoints={'TD3':(272,264),'PPO':(256,128)}
    jobs=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for c,(stop,pause) in endpoints.items():
            for role in ('continuous','interrupted'):
                jobs.append((c,role,pool.submit(run_segment,c,'T1',0,stop,smoke/role,smoke=True,
                    pause_at=pause if role=='interrupted' else None)))
        for c,role,f in jobs:
            r=f.result();assert r['status']==('paused' if role=='interrupted' else 'running'),r.get('failure')
    audit=[]
    for c,(stop,pause) in endpoints.items():
        r=run_segment(c,'T1',0,stop,smoke/'interrupted',smoke=True)
        assert r['status']=='running' and r['optimizer_steps']==expected_steps(c,stop)[0],r.get('failure')
        a=folder(c,'T1',0,smoke/'continuous');b=folder(c,'T1',0,smoke/'interrupted')
        for name in ('training_trace.json.gz','curve.json.gz'):assert read(a/name)==read(b/name),name
        def state(p):return torch.load(p/read(p/'restart/latest.json')['file'],map_location='cpu',weights_only=False)
        assert state(a)['signature']==state(b)['signature']
        curve=read(a/'curve.json.gz');trace=read(a/'training_trace.json.gz')
        for row in curve:
            assert row['post_update_evaluation'] and row['optimizer_steps']==expected_steps(c,row['episodes'])[0]
            assert row['learner_before']==row['learner_after']
        clipped=sum(bool(z['action_was_clipped']) for z in trace) if c=='PPO' else None
        if c=='PPO':
            assert clipped>0 and curve[1]['optimizer_steps']['policy_value']==40 and curve[-1]['optimizer_steps']['policy_value']==80
            assert curve[0]['learner_before']['policy_sha256']!=curve[1]['learner_before']['policy_sha256']
        audit.append(dict(method=c,pause_at=pause,continued_to=stop,exact_resume=True,
            optimizer_steps=r['optimizer_steps'],physical_training_sounds=stop*2,physical_evaluation_sounds=len(curve)*2,
            raw_clipped_samples=clipped,post_update_evaluations_verified=True))
    write(OUT/'preflight/smoke_audit.json',dict(passed=True,methods=audit,native_training=sum(r['physical_training_sounds'] for r in audit),
        native_evaluations=sum(r['physical_evaluation_sounds'] for r in audit),native_sounds=1068,
        exact_TD3_and_PPO_restart=True,PPO_rollout_boundary_only=True,teacher_transitions=0))
    for name in m['source_sha256']:
        dst=OUT/'executed_sources'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
    m['preflight_passed']=True;write(OUT/'manifest.json',m)
    print('Issue36 preflight passed',flush=True)


if __name__=='__main__':prepare()
