"""Issue 38: #36 TD3 with an external behaviour noise schedule only."""
from .issue36_data import (ROOT,OUT as PRIOR,OLD,BASE,TARGETS,SEEDS,BUDGET,sha,read,write,
                           target_path,target_data,installed_hashes,config as reference_config)
from .issue30_data import OUT as FIRST
from .issue36_training import (effective,geometry,save_full,load_full,FactorEnv,atomic_torch,
    pack,learner_signature,statistics,optimizers,lrs,numerical_check,metric_row,save_audio,
    episode,account,BaseCallback,Logger)
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from pathlib import Path
import copy
import json
import os
import signal
import time
import traceback
import numpy as np
import torch

OUT = ROOT/'results/Phase1/CaseA/map_8targets_td3_stabilization/experiments/noise_20261226_v1'
CACHE = ROOT/'.issue38-work'/OUT.name
NEW = ('A','C','D')
END = dict(A=.1,B=.1,C=.03,D=.01)
METHODS = ('SAC0','SAC','A','B','C','D')


def folder(c,t,s,output=OUT):
    if c=='SAC0':return FIRST/'runs'/t/f'seed_{s}'
    if c=='SAC':return OLD/'runs/E2'/t/f'seed_{s}'
    if c=='B':return PRIOR/'runs/TD3'/t/f'seed_{s}'
    assert c in NEW and t in TARGETS and s in SEEDS
    return output/'runs'/c/t/f'seed_{s}'


def config(c):
    return dict(reference_config('TD3'),warmup_episodes=16 if c=='A' else 256,
                mapping='linear' if c=='A' else 'log',voice_beta=0. if c=='A' else .2,
                sigma_end=END[c],ramp=[2048,3072])


def sigma(c,n):
    if n<=2048:return .1
    if n>=3072:return END[c]
    return .1+(END[c]-.1)*(n-2048)/1024


class BehaviourTD3(TD3):
    def _sample_action(self,learning_starts,action_noise=None,n_envs=1):
        n=self.num_timesteps+1
        assert action_noise is self.action_noise and n_envs==1
        action_noise._sigma.fill(sigma(self.condition,n))
        result=super()._sample_action(learning_starts,action_noise,n_envs)
        self.sample_record=(n,float(action_noise._sigma[0]),self.num_timesteps<learning_starts)
        return result


def make_agent(c,seed,env):
    agent=BehaviourTD3('MlpPolicy',env,seed=seed,device='cpu',learning_rate=3e-4,
        gamma=1.,batch_size=32,policy_kwargs=dict(net_arch=[128,128],activation_fn=torch.nn.ReLU),
        buffer_size=50000,learning_starts=config(c)['warmup_episodes'],train_freq=1,gradient_steps=1,
        action_noise=NormalActionNoise(np.zeros(3),.1*np.ones(3)))
    agent.condition=c
    return agent


def hashes():
    return {p.name:sha(p) for p in [ROOT/(n+'.py') for n in ('issue38_training','issue38_run','issue38_prepare')]}


def ready():
    m=read(OUT/'manifest.json')
    assert m['passed'] and hashes()==m['sources']
    assert all(sha(ROOT/k)==v for k,v in m['inputs'].items())


def inference(agent,method,t,s,n):
    return dict(policy=copy.deepcopy(agent.policy.state_dict()),method=method,target=t,seed=s,step=n,
                condition=agent.condition,source_sha256=hashes(),target_sha256=sha(target_path(t)))


def expected_steps(c,n):
    u=max(0,n-config(c)['warmup_episodes'])
    return dict(actor=u//2,critic=u),u


def run_segment(c,t,seed,stop=BUDGET,output=OUT,*,smoke=False,pause_at=None):
    method='TD3'
    assert c in NEW and 0<stop<=BUDGET
    if not smoke:ready()
    p=folder(c,t,seed,output)
    restart=CACHE/output.name/c/t/str(seed)
    if (p/'summary.json').exists():
        s=read(p/'summary.json');assert s['status']=='complete' and s['source_sha256']==hashes()
        for name,h in s['artifact_sha256'].items():assert sha(p/name)==h
        return s
    p.mkdir(parents=True,exist_ok=True)
    train,ev=FactorEnv(t,'A' if c=='A' else 'D'),FactorEnv(t,'A' if c=='A' else 'D');agent=make_agent(c,seed,train)
    agent.get_env().reset()
    actual=effective(agent,method);net=geometry(agent,method)
    required=read(OUT/'preflight/effective_settings.json')[c]
    assert actual==required['effective'] and net==required['network']
    cp=p/'config.json'
    if not cp.exists():
        assert not any(o.state for o in optimizers(agent,method).values())
        if method=='TD3':assert agent.replay_buffer.size()==0
        write(cp,dict(method=method,condition=c,target=t,seed=seed,settings=config(c),effective_hyperparameters=actual,
            network_geometry=net,source_sha256=hashes(),target_sha256=sha(target_path(t)),
            initial_policy_sha256=learner_signature(agent)['policy_sha256'],independent_initialization=True,
            goal_conditioning=False,transfer=False,smoke=smoke))
    else:assert read(cp)['source_sha256']==hashes()
    latest=restart/'latest.json';resumed=latest.exists()
    if resumed:
        ptr=read(latest);assert sha(restart/ptr['file'])==ptr['sha256'];state=load_full(restart/ptr['file'],agent,method,train,ev)
    else:
        assert not list((restart).glob('state_*.pt'))
        state=dict(trace=[],curve=[],best={},snapshots={},selected_model=None,points={},
            optimizer_steps={k:0 for k in optimizers(agent,method)},transition_checks=0,
            numeric={},segments=[],cpu_s=0.,training_wall_s=0.,eval_wall_s=0.)
    trace,curve,best,snapshots=(state[k] for k in ('trace','curve','best','snapshots'))
    start_step=int(agent.num_timesteps);assert start_step<=stop
    started=time.perf_counter();cpu=time.process_time();eval_wall=0.;hooks=[];term=[False]
    old_handler=signal.signal(signal.SIGTERM,lambda *_:term.__setitem__(0,True))
    class FiniteLogger(Logger):
        def record(self,key,value,exclude=None):
            if isinstance(value,(int,float,np.number)):
                if not np.isfinite(value):raise FloatingPointError(key)
            return super().record(key,value,exclude)
    agent.set_logger(FiniteLogger(None,[]))
    for label,opt in optimizers(agent,method).items():
        def pre(opt,args,kwargs,label=label):
            lrs(agent,method);q=numerical_check(opt,gradients=True)
            d=state['numeric'].setdefault(label,{})
            for k,v in q.items():d[k]=max(d.get(k,0.),v)
        def post(opt,args,kwargs,label=label):
            state['optimizer_steps'][label]+=1;lrs(agent,method);numerical_check(opt,gradients=False)
        hooks.extend((opt.register_step_pre_hook(pre),opt.register_step_post_hook(post)))

    def examine(n):
        expected,updates=expected_steps(c,n)
        assert agent.num_timesteps==n and agent._n_updates==updates
        assert state['optimizer_steps']==expected and state['transition_checks']==n
        assert train.completed_episodes==n and len(trace)==n

    def evaluate(n):
        nonlocal eval_wall
        if curve and curve[-1]['episodes']==n:return
        examine(n)
        tick=time.perf_counter();before=learner_signature(agent);mode=agent.policy.training
        m,v=episode(ev,agent=agent);stats=dict(deterministic=True,external_sigma=0.)
        agent.policy.set_training_mode(mode)
        assert learner_signature(agent)==before
        r=metric_row(m,v,n,policy_statistics=stats,gradient_updates=int(agent._n_updates),
            optimizer_steps=dict(state['optimizer_steps']),optimizer_lrs=lrs(agent,method),
            learner_before=before,learner_after=before,post_update_evaluation=True)
        curve.append(r);snapshots['final']=v
        if 'selected' not in best or r['weighted_loss']<best['selected']['weighted_loss']:
            best['selected']=r;snapshots['selected']=v;state['selected_model']=inference(agent,method,t,seed,n)
        eval_wall+=time.perf_counter()-tick

    class Observe(BaseCallback):
        def _on_step(self):
            info=self.locals['infos'][0];n=self.num_timesteps
            assert self.locals['dones'][0] and not info['TimeLimit.truncated']
            row=dict(episodes=n,acoustic_error=info['acoustic_error'],acoustic_components=info['acoustic_components'],
                weighted_loss=info['weighted_loss'],J0=info['J0'],J_beta=info['J_beta'],P_voice=info['P_voice'],
                failed=info['failed'],sustained_voiced=info['sustained_voiced'],generated_silent=info['generated_silent'],
                action=info['applied_action'],physical_controls=info['applied_controls'],
                reward=float(self.locals['rewards'][0]),initial_random=agent.sample_record[2],sigma=agent.sample_record[1])
            assert agent.sample_record==(n,sigma(c,n),n<=agent.learning_starts)
            if method=='TD3':
                a=self.locals['buffer_actions'][0]
                # SB3 unscale can round float32 by one ulp.
                np.testing.assert_array_equal(agent.policy.unscale_action(a),np.asarray(row['action'],np.float32))
                row.update(stored_action=a.tolist(),action_was_clipped=None,buffer_kind='Replay_normalized')
            trace.append(row)
            for role,k in (('training_best_J','weighted_loss'),('training_best_E','acoustic_error')):
                if role not in best or row[k]<best[role][k]:
                    best[role]=dict(row);snapshots[role]={key:v.copy() for key,v in train.last_values.items()}
            return True

        def _on_rollout_end(self):
            if method=='TD3':
                b=agent.replay_buffer;i=(b.pos-1)%b.buffer_size;r=trace[-1]
                np.testing.assert_array_equal(b.actions[i,0],np.asarray(r['stored_action'],np.float32))
                assert b.rewards[i,0]==np.float32(r['reward']) and b.dones[i,0]==1 and b.timeouts[i,0]==0
                np.testing.assert_array_equal(b.observations[i,0],[-1,0,0,0,0,0,0,0])
                np.testing.assert_array_equal(b.next_observations[i,0],[1,0,0,0,0,0,0,0])
                state['transition_checks']+=1
    def publish(n,*,boundary=False):
        restart.mkdir(parents=True,exist_ok=True)
        name=f'state_{n:05d}'+(f'_boundary_{len(state["segments"]):03d}' if boundary else '')+'.pt'
        dest=restart/name
        assert not dest.exists()
        save_full(dest,agent,method,train,ev,state)
        digest=sha(dest);write(latest,dict(file=str(dest.relative_to(restart)),sha256=digest,step=n))
        pack(p/'curve.json.gz',curve);pack(p/'training_trace.json.gz',trace)
        # Retain two most recent complete states; each removal documented.
        generations=sorted((restart).glob('state_*.pt'))
        retired=read(restart/'retired.json') if (restart/'retired.json').exists() else []
        for old in generations[:-2]:
            retired.append(dict(old=str(old.relative_to(restart)),new=str(dest.relative_to(restart)),bytes=old.stat().st_size,
                SHA256=sha(old),replacement_SHA256=digest,reason='Superseded checkpoint; two latest verified states retained'))
            write(restart/'retired.json',retired);old.unlink()

    def save_point():
        n=BUDGET;d=p/'points/step_04096';d.mkdir(parents=True,exist_ok=False)
        roles=dict(final=curve[-1],selected=best['selected'],training_best_J=best['training_best_J'],training_best_E=best['training_best_E'])
        for r in roles:save_audio(d/f'{r}.npz',snapshots[r])
        atomic_torch(d/'final.pt',inference(agent,method,t,seed,n));atomic_torch(d/'selected.pt',state['selected_model'])
        write(d/'metrics.json',roles);write(d/'hashes.json',{f.name:sha(f) for f in d.iterdir() if f.is_file()})
        state['points'][str(n)]=roles

    status='running'
    try:
        if not curve:evaluate(0);publish(0)
        while agent.num_timesteps<stop:
            n=int(agent.num_timesteps);end=min(stop,((n//128)+1)*128)
            if pause_at is not None and n<pause_at<end:
                assert method=='TD3';end=pause_at
            agent.learn(total_timesteps=end-n,reset_num_timesteps=False,callback=Observe())
            examine(end)
            if end%128==0:
                evaluate(end)
                write(p/'progress.json',dict(method=method,condition=c,target=t,seed=seed,step=end,gradient_updates=agent._n_updates,
                    optimizer_steps=state['optimizer_steps']))
            if end%1024==0 and end<stop:publish(end)
            if end==2048 and not smoke:
                baseline=folder('B',t,seed)
                if c in 'CD':
                    check_prefix(p,baseline,trace,curve)
            if pause_at==end:os.kill(os.getpid(),signal.SIGTERM)
            if term[0]:status='paused';break
        if status!='paused':
            examine(stop)
            if stop==BUDGET:save_point();status='complete'
    except Exception as exc:
        status='failed';state['failure']=dict(error=str(exc),traceback=traceback.format_exc())
        write(p/f'failure_at_{agent.num_timesteps:05d}.json',state['failure'])
    finally:
        state['cpu_s']+=time.process_time()-cpu
        elapsed=time.perf_counter()-started
        state['training_wall_s']+=max(0.,elapsed-eval_wall);state['eval_wall_s']+=eval_wall
        state['segments'].append(dict(start=start_step,end=int(agent.num_timesteps),status=status,resumed=resumed,wall_s=elapsed))
        if status!='failed':publish(int(agent.num_timesteps),boundary=True)
        else:
            # Incomplete rollouts/updates are never published as valid restart states.
            pack(p/'failed_trace.json.gz',trace);pack(p/'failed_curve.json.gz',curve)
        result=dict(status=status,method=method,condition=c,target=t,seed=seed,step=int(agent.num_timesteps),smoke=smoke,
            points=state['points'],training=account(train,state['training_wall_s']),evaluation=account(ev,state['eval_wall_s']),
            optimizer_steps=state['optimizer_steps'],replay_checks=state['transition_checks'],
            independent_policy_evaluations=len(curve),gradient_updates=int(agent._n_updates),
            effective_hyperparameters=actual,network_geometry=net,numeric_max=state['numeric'],
            source_sha256=hashes(),target_sha256=sha(target_path(t)),segments=state['segments'],process_cpu_s=state['cpu_s'],failure=state.get('failure'))
        if status=='complete':
            result.update(final=state['points'][str(BUDGET)]['final'],selected=state['points'][str(BUDGET)]['selected'])
            result['artifact_sha256']={str(f.relative_to(p)):sha(f) for f in p.rglob('*') if f.is_file()}
            write(p/'summary.json',result)
        else:write(p/'segment_status.json',result)
        for h in hooks:h.remove()
        signal.signal(signal.SIGTERM,old_handler);train.close();ev.close()
    print(f'{c}/{t}/s{seed}: {status} at {result["step"]}',flush=True)
    return result


def check_prefix(p,baseline,trace,curve):
    original=read(baseline/'training_trace.json.gz')[:2048]
    evaluations=read(baseline/'curve.json.gz')[:17]
    def same(rows,old,ignore):
        return all({k:v for k,v in new.items() if k not in ignore}==
                   {k:v for k,v in prev.items() if k not in ignore}
                   for new,prev in zip(rows,old,strict=True))
    audit=dict(training=same(trace,original,{'sigma'}),
               evaluation=same(curve,evaluations,{'policy_statistics'}))
    write(p/'prefix.json',audit)
    assert all(audit.values()),audit
