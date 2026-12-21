"""Stock TD3/PPO, independent post-update evaluations and exact boundary restart."""
import copy
import json
import os
import random
import signal
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import TD3,PPO
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger
from .issue36_data import *
from .issue33_training import FactorEnv
from .issue34_training import atomic_torch,pack,COUNTERS,AGENT_FIELDS
from .issue14 import learner_signature
from .issue27g_agent import statistics,geometry as old_geometry
from .issue27f_agent import optimizers,lrs
from .issue25_agent import numerical_check
from .issue19_data import metric_row,save_audio
from .constant020_env import episode,account


def make_agent(method,seed,env):
    kw=dict(policy='MlpPolicy',env=env,seed=seed,device='cpu',verbose=0,
        learning_rate=LR,gamma=1.,batch_size=32)
    if method=='TD3':
        return TD3(**kw,policy_kwargs=dict(net_arch=[128,128],activation_fn=torch.nn.ReLU),
            buffer_size=50000,learning_starts=256,train_freq=1,gradient_steps=1,
            action_noise=NormalActionNoise(np.zeros(3),.1*np.ones(3)))
    if method=='PPO':
        return PPO(**kw,policy_kwargs=dict(net_arch=dict(pi=[128,128],vf=[128,128]),activation_fn=torch.nn.ReLU),
            n_steps=128,n_epochs=10,clip_range=.2)
    raise ValueError(method)


def effective(agent,method):
    fields=('learning_rate','gamma','batch_size','buffer_size','learning_starts','gradient_steps','tau',
        'policy_delay','target_policy_noise','target_noise_clip','n_steps','n_epochs','gae_lambda','ent_coef',
        'vf_coef','max_grad_norm','normalize_advantage','target_kl','use_sde')
    r={k:getattr(agent,k) for k in fields if hasattr(agent,k)}
    if method=='PPO':r.update(clip_range=float(agent.clip_range(1.)),clip_range_vf=agent.clip_range_vf)
    else:r['train_freq']=dict(frequency=agent.train_freq.frequency,unit=agent.train_freq.unit.value)
    r.update(device=str(agent.device),net_arch=agent.policy.net_arch,
        optimizer_groups={k:[{n:v for n,v in g.items() if n!='params'} for g in opt.param_groups] for k,opt in optimizers(agent,method).items()})
    return json.loads(json.dumps(r))


def geometry(agent,method):
    r=old_geometry(agent,method)
    assert agent.policy.activation_fn is torch.nn.ReLU
    r['activation']='ReLU'
    if method=='PPO':
        assert sum(isinstance(m,torch.nn.ReLU) for m in agent.policy.mlp_extractor.modules())==4
    return r


def expected_steps(method,n):
    if method=='TD3':
        updates=max(0,n-256)
        return dict(actor=updates//2,critic=updates),updates
    assert n%128==0
    rollouts=n//128
    return dict(policy_value=rollouts*40),rollouts*10


def inference(agent,method,t,s,n):
    return dict(policy=copy.deepcopy(agent.policy.state_dict()),method=method,target=t,seed=s,step=n,
        source_sha256=hashes(),target_sha256=sha(target_path(t)))


def load_inference(path):
    z=torch.load(path,map_location='cpu',weights_only=True)
    assert z['source_sha256']==hashes() and z['target_sha256']==sha(target_path(z['target']))
    env=FactorEnv(z['target'],'D')
    try:a=make_agent(z['method'],z['seed'],env)
    finally:env.close()
    a.policy.load_state_dict(z['policy']);return a,z


def buffer_name(method):return 'replay_buffer' if method=='TD3' else 'rollout_buffer'


def save_full(path,agent,method,train,ev,state):
    before=learner_signature(agent)
    payload=dict(format='issue36-full-restart-v1',method=method,source_sha256=hashes(),
        policy=agent.policy.state_dict(),optimizers={k:o.state_dict() for k,o in optimizers(agent,method).items()},
        buffer=getattr(agent,buffer_name(method)),action_noise=agent.action_noise if method=='TD3' else None,
        fields={k:getattr(agent,k) for k in AGENT_FIELDS},policy_training=agent.policy.training,
        python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        action_rng=agent.action_space.np_random.bit_generator.state,train_rng=train.np_random.bit_generator.state,
        evaluation_rng=ev.np_random.bit_generator.state,train_counters={k:getattr(train,k) for k in COUNTERS},
        evaluation_counters={k:getattr(ev,k) for k in COUNTERS},signature=before,state=state)
    atomic_torch(path,payload)
    assert learner_signature(agent)==before


def load_full(path,agent,method,train,ev):
    z=torch.load(path,map_location='cpu',weights_only=False)
    assert z['format']=='issue36-full-restart-v1' and z['method']==method and z['source_sha256']==hashes()
    agent.get_env().reset()
    agent.policy.load_state_dict(z['policy'])
    for k,o in optimizers(agent,method).items():o.load_state_dict(z['optimizers'][k])
    setattr(agent,buffer_name(method),z['buffer']);z['buffer'].device=agent.device
    if method=='TD3':agent.action_noise=z['action_noise']
    for k,v in z['fields'].items():setattr(agent,k,v)
    agent.policy.set_training_mode(z['policy_training'])
    for env,prefix in ((train,'train'),(ev,'evaluation')):
        for k,v in z[prefix+'_counters'].items():setattr(env,k,v)
        env.np_random.bit_generator.state=z[prefix+'_rng']
    agent.action_space.np_random.bit_generator.state=z['action_rng']
    random.setstate(z['python_rng']);np.random.set_state(z['numpy_rng']);torch.set_rng_state(z['torch_rng'])
    assert learner_signature(agent)==z['signature']
    lrs(agent,method)
    return z['state']


def run_segment(method,t,seed,stop=BUDGET,output=OUT,*,smoke=False,pause_at=None):
    torch.set_num_threads(1)
    assert method in NEW and 0<stop<=BUDGET and (method!='PPO' or stop%128==0)
    inputs(read(OUT/'preflight/protocol.json')) if smoke else ready()
    p=folder(method,t,seed,output)
    if (p/'summary.json').exists():
        s=read(p/'summary.json');assert s['status']=='complete' and s['source_sha256']==hashes()
        for name,h in s['artifact_sha256'].items():assert sha(p/name)==h
        return s
    p.mkdir(parents=True,exist_ok=True)
    train,ev=FactorEnv(t,'D'),FactorEnv(t,'D');agent=make_agent(method,seed,train)
    agent.get_env().reset()
    actual=effective(agent,method);net=geometry(agent,method)
    required=read(OUT/'preflight/effective_settings.json')[method]
    assert actual==required['effective'] and net==required['network']
    cp=p/'config.json'
    if not cp.exists():
        assert not any(o.state for o in optimizers(agent,method).values())
        if method=='TD3':assert agent.replay_buffer.size()==0
        write(cp,dict(method=method,target=t,seed=seed,settings=config(method),effective_hyperparameters=actual,
            network_geometry=net,source_sha256=hashes(),target_sha256=sha(target_path(t)),
            initial_policy_sha256=learner_signature(agent)['policy_sha256'],independent_initialization=True,
            goal_conditioning=False,transfer=False,smoke=smoke))
    else:assert read(cp)['source_sha256']==hashes()
    latest=p/'restart/latest.json';resumed=latest.exists()
    if resumed:
        ptr=read(latest);assert sha(p/ptr['file'])==ptr['sha256'];state=load_full(p/ptr['file'],agent,method,train,ev)
    else:
        assert not list((p/'restart').glob('state_*.pt'))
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
        expected,updates=expected_steps(method,n)
        assert agent.num_timesteps==n and agent._n_updates==updates
        assert state['optimizer_steps']==expected and state['transition_checks']==n
        assert train.completed_episodes==n and len(trace)==n

    def evaluate(n):
        nonlocal eval_wall
        if curve and curve[-1]['episodes']==n:return
        examine(n)
        tick=time.perf_counter();before=learner_signature(agent);mode=agent.policy.training
        m,v=episode(ev,agent=agent);stats=statistics(agent,method)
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
                reward=float(self.locals['rewards'][0]),initial_random=method=='TD3' and n<=256)
            if method=='PPO':
                raw=self.locals['actions'][0];executed=self.locals['clipped_actions'][0]
                np.testing.assert_array_equal(np.clip(raw,-1,1),executed)
                np.testing.assert_array_equal(executed,np.asarray(row['action'],np.float32))
                row.update(stored_action=raw.tolist(),sampled_log_prob=float(self.locals['log_probs'].detach().cpu().numpy()[0]),
                    sampled_value=float(self.locals['values'].detach().cpu().numpy().ravel()[0]),
                    action_was_clipped=bool(np.any(abs(raw)>1)),buffer_kind='Rollout_raw_Gaussian')
            else:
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
            else:
                b=agent.rollout_buffer;rows=trace[-128:]
                assert b.full
                np.testing.assert_array_equal(b.actions[:,0],np.asarray([r['stored_action'] for r in rows],np.float32))
                np.testing.assert_array_equal(b.rewards[:,0],np.asarray([r['reward'] for r in rows],np.float32))
                np.testing.assert_array_equal(b.log_probs[:,0],np.asarray([r['sampled_log_prob'] for r in rows],np.float32))
                np.testing.assert_array_equal(b.values[:,0],np.asarray([r['sampled_value'] for r in rows],np.float32))
                np.testing.assert_array_equal(b.episode_starts[:,0],np.ones(128))
                np.testing.assert_allclose(b.returns[:,0],b.rewards[:,0],atol=1e-6,rtol=1e-6)
                state['transition_checks']+=128

    def publish(n,*,boundary=False):
        name=f'state_{n:05d}'+(f'_boundary_{len(state["segments"]):03d}' if boundary else '')+'.pt'
        dest=p/'restart'/name
        assert not dest.exists()
        save_full(dest,agent,method,train,ev,state)
        digest=sha(dest);write(latest,dict(file=str(dest.relative_to(p)),sha256=digest,step=n))
        pack(p/'curve.json.gz',curve);pack(p/'training_trace.json.gz',trace)
        # Retain two most recent complete states; each removal documented.
        generations=sorted((p/'restart').glob('state_*.pt'))
        retired=read(p/'restart/retired.json') if (p/'restart/retired.json').exists() else []
        for old in generations[:-2]:
            retired.append(dict(old=str(old.relative_to(p)),new=str(dest.relative_to(p)),bytes=old.stat().st_size,
                SHA256=sha(old),replacement_SHA256=digest,reason='Superseded checkpoint; two latest verified states retained'))
            write(p/'restart/retired.json',retired);old.unlink()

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
                write(p/'progress.json',dict(method=method,target=t,seed=seed,step=end,gradient_updates=agent._n_updates,
                    optimizer_steps=state['optimizer_steps']))
            if end%1024==0 and end<stop:publish(end)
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
        result=dict(status=status,method=method,target=t,seed=seed,step=int(agent.num_timesteps),smoke=smoke,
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
    print(f'{method}/{t}/s{seed}: {status} at {result["step"]}',flush=True)
    return result
