"""SAC128 lambda=.75: Issue22 schedule, changing Target/save/evaluation only."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
import json
from pathlib import Path
import time
import numpy as np
from .issue30_data import (ROOT,OUT,BASE,TARGETS,SEEDS,CONFIG,sha,read,write,pack,hashes,
                           inputs,ready,folder,target_path)
from .issue30_env import MapTargetEnv
from .constant020_env import episode,account
from .issue21_training import make_agent,network_geometry
from .issue22_data import policy_statistics
from .issue19_data import metric_row,save_audio
from .issue14 import effective_hyperparameters,learner_signature


def checkpoint(path,agent,t,seed,row):
    import torch
    torch.save(dict(policy=agent.policy.state_dict(),log_ent_coef=agent.log_ent_coef.detach().clone(),
                    target=t,seed=seed,step=row['episodes'],target_sha256=sha(target_path(t)),
                    source_sha256=hashes(),format='Inference policy/target-Critic/entropy; no Replay or optimizer resume state'),path)


def load_checkpoint(path):
    import torch
    z=torch.load(path,map_location='cpu',weights_only=True)
    assert z['source_sha256']==hashes() and z['target_sha256']==sha(target_path(z['target']))
    env=MapTargetEnv(z['target'])
    try:a=make_agent('SAC',128,z['seed'],env,CONFIG)
    finally:env.close()
    a.policy.load_state_dict(z['policy'])
    with torch.no_grad():a.log_ent_coef.copy_(z['log_ent_coef'])
    return a,z


def run_one(t,seed,output=OUT,*,smoke=False):
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import Logger
    torch.set_num_threads(1)
    m=inputs(read(OUT/'preflight/protocol.json')) if smoke else ready()
    cfg=dict(CONFIG);cfg.update(episodes=64,eval_every_episodes=64) if smoke else None
    budget=cfg['episodes'];path=folder(t,seed,output)
    if (path/'summary.json').exists():
        old=read(path/'summary.json')
        assert old['source_sha256']==hashes()
        for p,h in old.get('artifact_sha256',{}).items():assert sha(path/p)==h,p
        return old  # completed/failed runs are never repeated
    if path.exists():raise FileExistsError(f'Unfinished run preserved without restart: {path}')
    path.mkdir(parents=True)
    train,evaluation=MapTargetEnv(t),MapTargetEnv(t)
    started=time.perf_counter();cpu=time.process_time();eval_wall=artifact_wall=0.
    trace=[];curve=[];snapshots={};best={};hooks=[];steps=dict(actor=0,critic=0,entropy=0);numeric={};checks=0
    agent=None
    try:
        agent=make_agent('SAC',128,seed,train,cfg)
        effective=json.loads(json.dumps(effective_hyperparameters(agent)));net=network_geometry(agent,128)
        previous=read(BASE/f'runs/lambda_0p75/seed_{seed}/summary.json')
        assert effective==previous['effective_hyperparameters'],'A baseline algorithm/optimizer setting changed'
        assert net==previous['network_geometry']
        assert agent.replay_buffer.size()==0
        write(path/'config.json',dict(target=t,target_uid=f'caseA.map8.{t}',seed=seed,smoke=smoke,settings=cfg,
                                      effective_hyperparameters=effective,network_geometry=net,source_sha256=hashes(),
                                      target_sha256=sha(target_path(t)),goal_conditioning=False,transfer=False))
        class FiniteLogger(Logger):
            def record(self,key,value,exclude=None):
                if isinstance(value,(float,int,np.number)):
                    if not np.isfinite(value):raise FloatingPointError(f'Nonfinite metric {key}')
                    item=numeric.setdefault(key,dict(count=0,minimum=float(value),maximum=float(value)))
                    item.update(count=item['count']+1,minimum=min(item['minimum'],float(value)),maximum=max(item['maximum'],float(value)))
                return super().record(key,value,exclude)
        agent.set_logger(FiniteLogger(None,[]))
        # Identical to Issue22 guards: observe nonfinite values, no new clipping,
        # LR interventions, numeric magnitude threshold, or altered SAC updates.
        for name,opt in [('actor',agent.actor.optimizer),('critic',agent.critic.optimizer),('entropy',agent.ent_coef_optimizer)]:
            def pre(opt,args,kwargs):
                for group in opt.param_groups:
                    for p in group['params']:
                        if p.grad is not None and not torch.isfinite(p.grad).all():raise FloatingPointError('Nonfinite gradient')
            def post(opt,args,kwargs,name=name):
                steps[name]+=1
                for group in opt.param_groups:
                    for p in group['params']:
                        if not torch.isfinite(p).all():raise FloatingPointError('Nonfinite parameter')
            hooks.extend([opt.register_step_pre_hook(pre),opt.register_step_post_hook(post)])
        def evaluate(n):
            nonlocal eval_wall,artifact_wall
            before=learner_signature(agent);tick=time.perf_counter()
            metrics,values=episode(evaluation,agent=agent);eval_wall+=time.perf_counter()-tick
            policy=policy_statistics(agent);assert learner_signature(agent)==before
            row=metric_row(metrics,values,n,gradient_updates=int(agent._n_updates),policy_statistics=policy,
                           learner_before=before,learner_after=before)
            curve.append(row);snapshots['final']=values;tick=time.perf_counter()
            for role,key in [('selected','weighted_loss'),('posthoc','acoustic_error')]:
                if role not in best or row[key]<best[role][key]:
                    best[role]=row;snapshots[role]=values;checkpoint(path/f'{role}.pt',agent,t,seed,row)
            if n==budget:checkpoint(path/'final.pt',agent,t,seed,row)
            artifact_wall+=time.perf_counter()-tick
        def check_replay():
            nonlocal checks
            if len(trace)==checks:return
            p=(agent.replay_buffer.pos-1)%agent.replay_buffer.buffer_size;row=trace[-1]
            np.testing.assert_array_equal(agent.replay_buffer.actions[p,0],np.asarray(row['action'],np.float32))
            assert agent.replay_buffer.rewards[p,0]==np.float32(row['reward'])
            assert agent.replay_buffer.dones[p,0]==1 and agent.replay_buffer.timeouts[p,0]==0
            np.testing.assert_array_equal(agent.replay_buffer.observations[p,0],[-1,0,0,0,0,0,0,0])
            np.testing.assert_array_equal(agent.replay_buffer.next_observations[p,0],[1,0,0,0,0,0,0,0])
            checks+=1
        class Evaluation(BaseCallback):
            def _on_step(self):
                info=self.locals['infos'][0]
                trace.append(dict(episodes=self.num_timesteps,acoustic_error=info['acoustic_error'],
                                  acoustic_components=info['acoustic_components'],weighted_loss=info['weighted_loss'],
                                  failed=info['failed'],sustained_voiced=info['sustained_voiced'],
                                  generated_silent=info['generated_silent'],action=info['applied_action'],
                                  physical_controls=info['applied_controls'],reward=float(self.locals['rewards'][0]),
                                  alpha_before_update=float(agent.log_ent_coef.exp())))
                if not best.get('training_best') or info['weighted_loss']<best['training_best']['weighted_loss']:
                    best['training_best']=dict(trace[-1]);snapshots['training_best']=dict(audio=np.concatenate(train.audio).copy(),
                        physical_controls=np.asarray(train.applied_control_history).copy(),actions=np.asarray(train.actions).copy())
                return True
            def _on_rollout_start(self):
                check_replay();n=train.completed_episodes
                if 0<n<budget and n%cfg['eval_every_episodes']==0:evaluate(n)
                if n and n%256==0:write(path/'progress.json',dict(target=t,seed=seed,step=n,elapsed_s=time.perf_counter()-started))
        evaluate(0)
        assert curve[0]['learner_before']['policy_sha256']==previous['initial']['learner_before']['policy_sha256']
        tick=time.perf_counter();e0=eval_wall;a0=artifact_wall
        agent.learn(total_timesteps=budget,callback=Evaluation());check_replay()
        training_wall=time.perf_counter()-tick-(eval_wall-e0)-(artifact_wall-a0)
        evaluate(budget)
        assert agent.num_timesteps==budget and agent._n_updates==budget-16
        assert all(n==budget-16 for n in steps.values()) and checks==budget
        roles=dict(final=curve[-1],selected=best['selected'],posthoc=best['posthoc'],training_best=best['training_best'])
        for role,values in snapshots.items():save_audio(path/f'{role}.npz',values)
        status='complete'
        result=dict(status=status,target=t,seed=seed,initial=curve[0],**roles,training=account(train,training_wall),
                    evaluation=account(evaluation,eval_wall),independent_policy_evaluations=len(curve),gradient_updates=int(agent._n_updates),
                    optimizer_steps=steps,replay_checks=checks,effective_hyperparameters=effective,network_geometry=net,
                    numeric_training_metrics=numeric,elapsed_s=time.perf_counter()-started,process_cpu_s=time.process_time()-cpu,
                    artifact_wall_s=artifact_wall,source_sha256=hashes(),target_sha256=sha(target_path(t)),smoke=smoke)
    except Exception as exc:
        import traceback
        failure=dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
        write(path/'failure.json',failure)
        result=dict(status='failed',target=t,seed=seed,failure=failure,source_sha256=hashes(),smoke=smoke,
                    training=account(train,time.perf_counter()-started),evaluation=account(evaluation,eval_wall),
                    independent_policy_evaluations=len(curve),optimizer_steps=steps,replay_checks=checks,
                    elapsed_s=time.perf_counter()-started,process_cpu_s=time.process_time()-cpu)
    finally:
        for h in hooks:h.remove()
        pack(path/'curve.json.gz',curve);pack(path/'training_trace.json.gz',trace)
        result['artifact_sha256']={str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file()}
        write(path/'summary.json',result);train.close();evaluation.close()
    print(f'{t}/seed{seed}: {result["status"]}, actions={result["training"]["episodes"]}',flush=True)
    return result


def train(workers=24):
    ready();tick=time.perf_counter();results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={pool.submit(run_one,t,s):(t,s) for t in TARGETS for s in SEEDS}
        for f in as_completed(futures):
            t,s=futures[f]
            try:results.append(f.result())
            except Exception as exc:
                write(folder(t,s)/'driver_failure.json',dict(type=type(exc).__name__,message=str(exc)))
                results.append(dict(status='driver_failed',target=t,seed=s))
    write(OUT/'execution.json',dict(registered_runs=24,complete_runs=sum(r['status']=='complete' for r in results),
        failed_runs=sum(r['status']!='complete' for r in results),workers=workers,wall_s=time.perf_counter()-tick,
        training_candidates=sum(r.get('training',{}).get('episodes',0) for r in results),
        independent_evaluations=sum(r.get('independent_policy_evaluations',0) for r in results),
        failures=[dict(target=r['target'],seed=r['seed'],failure=r.get('failure')) for r in results if r['status']!='complete']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=24);train(p.parse_args().workers)
