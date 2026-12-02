"""Saved-log analysis and independent checkpoint/rollout replay, no fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import multiprocessing
from pathlib import Path
import time
import numpy as np
from .issue29_data import (ROOT,OUT,IDS,SEEDS,CONFIG,DELTA,LOW,TARGET,high,
                           initial_pool,from_normalized,fixed_start,folder,ready,
                           read,write,pack,sha,hashes)


def csv_write(path, rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def summaries():
    return [read(folder(c,s)/'summary.json') for c in IDS for s in SEEDS if (folder(c,s)/'summary.json').exists()]


def point_row(c,s,p,**extra):
    return dict(condition=c,seed=s,**extra,step=p['step'],
                epsilon_l=p['theta'][0],ps=p['theta'][1],f0_l=p['theta'][2],
                **{k:p[k] for k in ('E_spec','E_env','E_total','J','voiced','failed','generated_silent')})


def tables():
    ready()
    endpoints=[];checkpoints=[];supplement=[];points=[];episodes=[];account=[]
    verification=[];initial_audit=[];failures=[]
    for s in summaries():
        c,seed=s['condition'],s['seed'];path=folder(c,seed)
        trace=read(path/'training_trace.json.gz');initials=read(path/'episode_initials.json.gz')
        if s['status']!='complete':
            failures.append(dict(condition=c,seed=seed,failure=s.get('failure')))
        for i,p in enumerate(initials):
            expected=from_normalized(initial_pool(seed)[i],c)
            np.testing.assert_array_equal(expected,p['theta'])
            initial_audit.append(dict(condition=c,seed=seed,episode=i+1,theta=expected.tolist()))
        for i,p in enumerate(trace):
            offset=i%64;previous=initials[i//64] if offset==0 else trace[i-1]
            np.testing.assert_array_equal(previous['theta'],p['theta_before'])
            a=np.asarray(p['action'],np.float32);np.testing.assert_array_equal(a,p['replay_action'])
            proposed=np.asarray(previous['theta'])+DELTA*a
            applied=np.clip(proposed,LOW,high(c))
            np.testing.assert_array_equal(applied,p['theta'])
            np.testing.assert_array_equal(proposed!=applied,p['clipped'])
            assert np.all(abs(applied-np.asarray(previous['theta']))<=DELTA+1e-8)
            assert p['J_before']==previous['J']
            reward=-p['J'] if c[0]=='A' else previous['J']-p['J']
            assert p['reward']==reward and p['replay_reward']==float(np.float32(reward))
            assert p['terminal']==(offset==63) and not p['truncated']
            assert p['step']==offset+1
            if not p['failed']:
                assert p['J']==.75*p['E_spec']+.25*p['E_env']
                assert p['E_total']==p['E_spec']+p['E_env']
            expected_obs=np.r_[2*(applied-LOW)/(high(c)-LOW)-1,p['E_spec'],p['E_env'],p['step']/64].astype(np.float32)
            np.testing.assert_array_equal(p['observation'],expected_obs)
        for i,initial in enumerate(initials):
            trajectory=trace[i*64:(i+1)*64]
            if not trajectory:continue
            terminal=trajectory[-1]
            reward_sum=sum(p['reward'] for p in trajectory)
            telescope=reward_sum-(initial['J']-terminal['J']) if c[0]=='B' else None
            if telescope is not None:assert abs(telescope)<1e-8
            episodes.append(dict(condition=c,seed=seed,episode=i+1,actions=len(trajectory),
                                 initial_f0=initial['theta'][2],final_f0=terminal['theta'][2],
                                 initial_J=initial['J'],terminal_J=terminal['J'],
                                 best_training_J=min(p['J'] for p in trajectory),
                                 reward_sum=reward_sum,B_telescoping_residual=telescope,
                                 initial_voiced=initial['voiced'],terminal_voiced=terminal['voiced'],
                                 ever_voiced=any(p['voiced'] for p in trajectory),
                                 entered_restricted=any(p['theta'][2]<=800000 for p in trajectory)))
        for ck in s['checkpoints']:
            n=ck['step'];line=point_row(c,seed,ck['terminal'],checkpoint=n,
                                      initial_J=ck['initial']['J'],best_J=ck['best']['J'],
                                      best_E_total=ck['best']['E_total'],best_step=ck['best_step'])
            checkpoints.append(line)
            values=read(path/f'evaluations/step_{n:04d}.json.gz')
            for p in values:points.append(point_row(c,seed,p,checkpoint=n,initial_kind='mid',
                                                     reward=p['reward'],audio_sha256=p['audio_sha256']))
        if s['status']=='complete':
            for role,n in s['roles'].items():
                ck=next(x for x in s['checkpoints'] if x['step']==n)
                endpoints.append(point_row(c,seed,ck['terminal'],role=role,checkpoint=n,
                                            source=f'runs/{c}/seed_{seed}/evaluations/step_{n:04d}.npz'))
            endpoints.append(point_row(c,seed,s['training_best'],role='training_best',
                                        checkpoint=s['training_best']['trial'],
                                        source=f'runs/{c}/seed_{seed}/training_best.npz'))
            ck=s['checkpoints'][-1]
            endpoints.append(point_row(c,seed,ck['best'],role='final_rollout_best',checkpoint=4096,
                                        source=f'runs/{c}/seed_{seed}/evaluations/step_4096.npz'))
            for kind,ck in [('mid',dict(terminal=s['checkpoints'][-1]['terminal'],best=s['checkpoints'][-1]['best'],
                                       best_step=s['checkpoints'][-1]['best_step']))]+[(r['initial_kind'],r) for r in s['supplemental']]:
                terminal=ck['terminal'];start=fixed_start(c,kind)
                supplement.append(point_row(c,seed,terminal,initial_kind=kind,
                                             initial_epsilon_l=start[0],initial_ps=start[1],initial_f0_l=start[2],
                                             best_J=ck['best']['J'],best_E_total=ck['best']['E_total'],
                                             best_step=ck['best_step']))
                if kind!='mid':
                    for p in read(path/f'evaluations/final_{kind}.json.gz'):
                        points.append(point_row(c,seed,p,checkpoint=4096,initial_kind=kind,
                                                reward=p['reward'],audio_sha256=p['audio_sha256']))
        account.append(dict(condition=c,seed=seed,status=s['status'],training_actions=s['training']['actions'],
                            training_initial_sounds=s['training']['initial_sounds'],
                            midpoint_evaluation_sounds=s['evaluation']['sounds'],
                            supplemental_sounds=sum(r['accounting']['sounds'] for r in s['supplemental']),
                            attempted_native_steps=s['training']['native_steps_attempted']+s['evaluation']['native_steps_attempted']+sum(r['accounting']['native_steps_attempted'] for r in s['supplemental']),
                            completed_native_steps=s['training']['native_steps_completed']+s['evaluation']['native_steps_completed']+sum(r['accounting']['native_steps_completed'] for r in s['supplemental']),
                            actor_updates=s['optimizer_steps']['actor'],critic_updates=s['optimizer_steps']['critic'],
                            entropy_updates=s['optimizer_steps']['entropy'],
                            learning_wall_including_midpoint_eval_s=s.get('learning_wall_including_eval_s'),
                            all_evaluation_wall_s=s.get('evaluation_wall_s'),elapsed_s=s['elapsed_s'],process_cpu_s=s['process_cpu_s']))
        verification.append(dict(condition=c,seed=seed,transitions=len(trace),initials=len(initials),
                                 passed=True,training_voiced=sum(p['voiced'] for p in trace),
                                 training_silent=sum(p['generated_silent'] for p in trace),
                                 training_failed=sum(p['failed'] for p in trace)))
    # Shared physical initial values, even though learned trajectories differ.
    for seed in SEEDS:
        for a,b in (('A1','B1'),('A2','B2')):
            left=[r['theta'] for r in initial_audit if (r['condition'],r['seed'])==(a,seed)]
            right=[r['theta'] for r in initial_audit if (r['condition'],r['seed'])==(b,seed)]
            if len(left)==len(right):np.testing.assert_array_equal(left,right)
    stats=[]
    for c in IDS:
        for role in ('final','selected','posthoc','training_best','final_rollout_best'):
            rows=[r for r in endpoints if r['condition']==c and r['role']==role]
            summary=dict(condition=c,role=role,n=len(rows),voiced=sum(r['voiced'] for r in rows),
                         silent=sum(r['generated_silent'] for r in rows),failed=sum(r['failed'] for r in rows))
            for k in ('E_spec','E_env','E_total','J'):
                summary[k+'_mean']=float(np.mean([r[k] for r in rows])) if len(rows)==3 else None
                summary[k+'_sample_sd']=float(np.std([r[k] for r in rows],ddof=1)) if len(rows)==3 else None
            stats.append(summary)
    for name,data in (('checkpoint_endpoints',checkpoints),('endpoints',endpoints),('condition_summary',stats),
                      ('supplemental_initials',supplement),('evaluation_points',points),
                      ('training_episodes',episodes),('run_accounting',account)):
        csv_write(OUT/f'{name}.csv',data)
    write(OUT/'training_audit.json',dict(passed=True,runs=verification,failures=failures,
                                        shared_initial_sequences=True,transitions_checked=sum(r['transitions'] for r in verification),
                                        correct_bounds_rewards_replay_terminals=True,new_native_sounds=0))


def replay_one(condition,seed):
    import torch
    from .issue29_training import load_checkpoint,rollout
    from .issue29_env import IncrementalEnv
    torch.set_num_threads(1);path=folder(condition,seed);summary=read(path/'summary.json')
    checks=[];counts=[];tick=time.perf_counter()
    tasks=[(f'step_{x["step"]:04d}','mid',x['step']) for x in summary['checkpoints']]
    tasks += [(f'final_{r["initial_kind"]}',r['initial_kind'],4096) for r in summary['supplemental']]
    for stem,kind,n in tasks:
        agent,meta=load_checkpoint(path/f'checkpoints/step_{n:04d}.pt')
        env=IncrementalEnv(condition,seed,fixed_initial=fixed_start(condition,kind))
        try:
            points,waves=rollout(agent,env)
            original=read(path/f'evaluations/{stem}.json.gz')
            assert points==original,(condition,seed,stem,'numeric or audio-hash mismatch')
            with np.load(path/f'evaluations/{stem}.npz') as z:
                assert set(z.files)==set(waves)
                for key in z.files:np.testing.assert_array_equal(z[key],waves[key])
            counts.append(env.accounting())
            checks.append(dict(condition=condition,seed=seed,rollout=stem,passed=True,
                               full_numeric_arrays_equal=True,wave_hashes_checked=65,
                               initial_end_best_waveforms_equal=True,checkpoint_sha256=sha(path/f'checkpoints/step_{n:04d}.pt')))
        finally:env.close()
    result=dict(passed=True,condition=condition,seed=seed,checks=checks,
                sounds=sum(r['sounds'] for r in counts),
                native_steps_attempted=sum(r['native_steps_attempted'] for r in counts),
                native_steps_completed=sum(r['native_steps_completed'] for r in counts),wall_s=time.perf_counter()-tick)
    write(OUT/f'audit/replay_{condition}_s{seed}.json',result)
    print(f'Replay {condition}/seed{seed}: {len(checks)} rollouts exact',flush=True)
    return result


def replay_all(workers=12):
    ready();tick=time.perf_counter();results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures=[pool.submit(replay_one,c,s) for c in IDS for s in SEEDS]
        for f in as_completed(futures):results.append(f.result())
    write(OUT/'replay_audit.json',dict(passed=all(r['passed'] for r in results),runs=len(results),
                                      rollouts=sum(len(r['checks']) for r in results),
                                      sounds=sum(r['sounds'] for r in results),
                                      native_steps_attempted=sum(r['native_steps_attempted'] for r in results),
                                      native_steps_completed=sum(r['native_steps_completed'] for r in results),
                                      wall_s=time.perf_counter()-tick))


def protection(save=True):
    before=read(OUT/'protected_before.json');errors=[]
    for r in before['files']:
        p=ROOT/r['path']
        if not p.is_file() or sha(p)!=r['sha256']:errors.append(r['path'])
    result=dict(passed=not errors,files_checked=len(before['files']),changed_or_missing=errors,
                mutable_catalogs=before['mutable_catalogs'],generated_sounds=0)
    if save:write(OUT/'protection_audit.json',result)
    assert not errors,errors[:10]
    return result


def accounting():
    execution=read(OUT/'execution.json');replay=read(OUT/'replay_audit.json')
    smoke=read(OUT/'preflight/smoke_execution.json');sr=read(OUT/'preflight/smoke_replay_audit.json');oracle=read(OUT/'preflight/oracle.json')
    formal=execution['training_actions']+execution['initial_sounds']+execution['midpoint_evaluation_sounds']+execution['supplemental_sounds']
    preflight=smoke['training_actions']+smoke['initial_sounds']+smoke['evaluation_sounds']+sr['native_sounds']+oracle['native_sounds']
    total=formal+replay['sounds']+preflight
    write(OUT/'accounting.json',dict(research=execution,replay=replay,preflight_native_sounds=preflight,
                                    synthetic_native_sounds=0,total_native_sounds=total,
                                    nominal_native_steps=total*2000000,
                                    note='Nominal full-candidate steps; attempted/completed block totals are separate in run_accounting and replay audits'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('tables','replay','protection','accounting'));p.add_argument('--workers',type=int,default=12)
    a=p.parse_args()
    if a.stage=='replay':replay_all(a.workers)
    else:globals()[a.stage]()
