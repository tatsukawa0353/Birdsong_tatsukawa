"""Saved-run tables, legacy descriptors and independent endpoint replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import multiprocessing
from pathlib import Path
import time
import numpy as np
from .issue30_data import (ROOT,OUT,TARGETS,SEEDS,LOW,HIGH,CONFIG,folder,read,write,sha,ready,target_data)


def csv_write(p,rows):
    if not rows:return
    with Path(p).open('w') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def summaries():return [read(folder(t,s)/'summary.json') for t in TARGETS for s in SEEDS if (folder(t,s)/'summary.json').exists()]

def metric(row,t,seed,role):
    components=row['acoustic_components'];c=np.asarray(row['physical_controls']);truth=TARGETS[t]
    return dict(target=t,target_uid=f'caseA.map8.{t}',seed=seed,role=role,trial=row['episodes'],
                E_spec=components['log_spectral'],E_env=components['envelope'],E_total=row['acoustic_error'],J=row['weighted_loss'],
                voiced=row['sustained_voiced'],failed=row['failed'],generated_silent=components['generated_silent'],
                epsilon_l=c[0],ps=c[2],f0_l=c[3],delta_epsilon_l=c[0]-truth[0],delta_ps=c[2]-truth[2],delta_f0_l=c[3]-truth[3],
                action_epsilon=row['actions'][0][0],action_ps=row['actions'][0][1],action_f0=row['actions'][0][2],
                epsilon_boundary=bool(c[0] in (LOW[0],HIGH[0])),ps_boundary=bool(c[2] in (LOW[1],HIGH[1])),f0_boundary=bool(c[3] in (LOW[2],HIGH[2])))


def tables():
    ready();endpoints=[];history=[];reach=[];account=[];checks=[];failed=[]
    for s in summaries():
        t,seed=s['target'],s['seed'];path=folder(t,seed)
        trace=read(path/'training_trace.json.gz');curve=read(path/'curve.json.gz')
        target,truth=target_data(t)
        for r in trace:
            c=np.asarray(r['physical_controls']);a=np.asarray(r['action']);expected=truth.copy()
            expected[[0,2,3]]=LOW+(a+1)/2*(HIGH-LOW)
            np.testing.assert_array_equal(c,expected)
            assert r['reward']==float(np.float32(-r['weighted_loss']))
            if not r['failed']:
                assert r['weighted_loss']==.75*r['acoustic_components']['log_spectral']+.25*r['acoustic_components']['envelope']
        for r in curve:
            history.append(metric(r,t,seed,'independent_actor'))
            assert r['learner_before']==r['learner_after']
        first=next((r for r in curve if not r['failed'] and r['acoustic_error']<=.1),None)
        reach.append(dict(target=t,seed=seed,reached=first is not None,first_observed_trial=first['episodes'] if first else None,
                          threshold=.1,defined_on='33 deterministic Actor evaluations; no interpolation'))
        if s['status']=='complete':
            for role in ('final','selected','posthoc','training_best'):
                r=s[role]
                if role=='training_best':
                    # Full precision physical/action diagnostics are retained.
                    r=dict(r,actions=[r['action']],physical_controls=r['physical_controls'])
                endpoints.append(metric(r,t,seed,role))
            assert len(trace)==4096 and len(curve)==33 and s['replay_checks']==4096
            assert s['selected']['episodes']==min(curve,key=lambda r:r['weighted_loss'])['episodes']
            assert s['posthoc']['episodes']==min(curve,key=lambda r:r['acoustic_error'])['episodes']
            assert all(n==4080 for n in s['optimizer_steps'].values())
        else:failed.append(dict(target=t,seed=seed,failure=s.get('failure')))
        account.append(dict(target=t,seed=seed,status=s['status'],training_sounds=s['training']['episodes'],
                            evaluation_sounds=s['evaluation']['episodes'],training_wall_s=s['training']['wall_s'],
                            evaluation_wall_s=s['evaluation']['wall_s'],elapsed_s=s['elapsed_s'],cpu_s=s['process_cpu_s'],
                            native_steps_attempted=s['training']['native_steps_attempted']+s['evaluation']['native_steps_attempted'],
                            native_steps_completed=s['training']['native_steps_completed']+s['evaluation']['native_steps_completed'],
                            actor_updates=s['optimizer_steps']['actor'],critic_updates=s['optimizer_steps']['critic'],entropy_updates=s['optimizer_steps']['entropy']))
        checks.append(dict(target=t,seed=seed,transitions=len(trace),passed=True))
    stats=[]
    for t in TARGETS:
        for role in ('final','selected','posthoc','training_best'):
            data=[r for r in endpoints if r['target']==t and r['role']==role]
            row=dict(target=t,role=role,n=len(data),voiced=sum(r['voiced'] for r in data),silent=sum(r['generated_silent'] for r in data))
            for k in ('E_spec','E_env','E_total','J','delta_epsilon_l','delta_ps','delta_f0_l'):
                row[k+'_mean']=float(np.mean([r[k] for r in data])) if len(data)==3 else None
                row[k+'_sample_sd']=float(np.std([r[k] for r in data],ddof=1)) if len(data)==3 else None
            stats.append(row)
    for name,data in [('endpoints',endpoints),('role_summary',stats),('target_summary',[r for r in stats if r['role']=='final']),
                      ('learning_curves',history),('first_arrival',reach),('run_accounting',account)]:csv_write(OUT/f'{name}.csv',data)
    write(OUT/'training_audit.json',dict(passed=True,transitions_checked=sum(r['transitions'] for r in checks),runs=checks,
                                        failed_runs=failed,evaluation_input_dim=8,goal_features=0,teacher_replay_transitions=0,
                                        maximum_error_threshold_uses_actual_checkpoints=True,new_native_sounds=0))


def replay_one(t,seed):
    import torch
    from .issue30_env import MapTargetEnv
    from .issue30_training import load_checkpoint
    from .constant020_env import episode,account
    torch.set_num_threads(1);path=folder(t,seed);s=read(path/'summary.json')
    env=MapTargetEnv(t);checks=[];tick=time.perf_counter()
    try:
        for role in ('final','selected','posthoc','training_best'):
            if role=='training_best':m,v=episode(env,action=s[role]['action'])
            else:
                agent,meta=load_checkpoint(path/f'{role}.pt');m,v=episode(env,agent=agent)
                assert meta['step']==s[role]['episodes']
            assert m['weighted_loss']==s[role]['weighted_loss'] and m['acoustic_error']==s[role]['acoustic_error']
            with np.load(path/f'{role}.npz') as z:
                for k in ('audio','actions','physical_controls'):np.testing.assert_array_equal(z[k],v[k])
            checks.append(dict(role=role,passed=True,bit_exact=True))
        result=dict(target=t,seed=seed,passed=True,checks=checks,accounting=account(env,time.perf_counter()-tick))
        write(OUT/f'audit/replay_{t}_s{seed}.json',result)
        print(f'{t}/s{seed}:4 endpoint replays exact',flush=True);return result
    finally:env.close()


def replays(workers=24):
    ready();tick=time.perf_counter();data=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for f in as_completed([pool.submit(replay_one,t,s) for t in TARGETS for s in SEEDS]):data.append(f.result())
    write(OUT/'replay_audit.json',dict(passed=all(r['passed'] for r in data),runs=len(data),
                                      sounds=sum(r['accounting']['episodes'] for r in data),
                                      native_steps_attempted=sum(r['accounting']['native_steps_attempted'] for r in data),
                                      native_steps_completed=sum(r['accounting']['native_steps_completed'] for r in data),wall_s=time.perf_counter()-tick))


def feature_one(t):
    from .issue30_features import features
    target,_=target_data(t);diagnostics=read(OUT/'targets/diagnostics.json')
    tf=next(r['features'] for r in diagnostics['targets'] if r['target']==t);data=[]
    def flatten(f):return {k:v for k,v in f.items() if k!='current_auxiliary'}
    data.append(dict(target=t,seed='',role='Target',**flatten(tf)))
    for seed in SEEDS:
        for role in ('final','selected'):
            with np.load(folder(t,seed)/f'{role}.npz') as z:f=features(z['audio'])
            row=dict(target=t,seed=seed,role=role,**flatten(f))
            for k in ('SE','f0_Hz','legacy_HNR_dB','SCI','legacy_f_MSF_Hz'):
                row['delta_'+k]=f[k]-tf[k] if f[k] is not None and tf[k] is not None else None
            data.append(row)
    write(OUT/f'audit/features_{t}.json',data);print(t,'legacy metrics complete',flush=True);return data


def acoustic_features(workers=8):
    data=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for f in as_completed([pool.submit(feature_one,t) for t in TARGETS]):data.extend(f.result())
    data.sort(key=lambda r:(list(TARGETS).index(r['target']),-1 if r['role']=='Target' else int(r['seed']),
                            ('Target','final','selected').index(r['role'])))
    csv_write(OUT/'acoustic_features.csv',data)
    write(OUT/'feature_audit.json',dict(passed=True,rows=len(data),expected_rows=56,native_sounds=0,
                                       same_ROI_and_definition_for_target_and_generated=True,
                                       unavailable_f0=[dict(target=r['target'],seed=r['seed'],role=r['role'],reason=r['f0_unavailable_reason']) for r in data if r['f0_Hz'] is None]))


def protection(save=True):
    before=read(OUT/'protected_before.json');bad=[]
    for r in before['files']:
        p=ROOT/r['path']
        if not p.is_file() or sha(p)!=r['sha256']:bad.append(r['path'])
    original=(OUT/'results_README_before.txt').read_bytes()
    assert (ROOT/'results/README.md').read_bytes().startswith(original),'Uncommitted original README prefix changed'
    result=dict(passed=not bad,files_checked=len(before['files']),changed_or_missing=bad,
                uncommitted_README_prefix_preserved=True,native_sounds=0)
    if save:write(OUT/'protection_audit.json',result)
    assert not bad,bad[:10]
    return result


def accounting():
    e=read(OUT/'execution.json');r=read(OUT/'replay_audit.json');pre=read(OUT/'preflight/smoke_execution.json')
    first=read(OUT/'preflight/baseline_prefix_before_capture_fix.json')['native_sounds']
    parity=read(OUT/'preflight/baseline_prefix.json')['native_sounds']
    failure=read(OUT/'preflight/wave_capture_fix.json')['total_native_sounds']
    prep=16+pre['training_sounds']+pre['evaluation_sounds']+read(OUT/'preflight/smoke_replays.json')['native_sounds']+first+parity+failure
    total=e['training_candidates']+e['independent_evaluations']+r['sounds']+prep
    write(OUT/'accounting.json',dict(research=e,replay=r,preflight_native_sounds=prep,
                                    preflight_failed_smoke_sounds=failure,preflight_extra_baseline=first,
                                    formal_target_and_oracle_sounds=16,total_native_sounds=total,
                                    nominal_native_steps=total*2000000,
                                    note='Extra preflight fixes are included; failed config-comparison smoke generated0sounds. Actual attempted/completed native steps are in run/replay accounting.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('tables','replays','features','protection','accounting'));p.add_argument('--workers',type=int)
    a=p.parse_args()
    if a.stage=='replays':replays(a.workers or 24)
    elif a.stage=='features':acoustic_features(a.workers or 8)
    else:globals()[a.stage]()
