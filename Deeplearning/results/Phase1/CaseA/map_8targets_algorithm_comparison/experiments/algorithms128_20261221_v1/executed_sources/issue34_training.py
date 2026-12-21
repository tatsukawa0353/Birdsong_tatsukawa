"""Independent SAC runs, exact resumable chunks and immutable horizon snapshots."""
import copy
import gzip
import json
import os
from pathlib import Path
import random
import signal
import time
import traceback
import numpy as np
from .issue34_data import (ROOT, OUT, BASE, OLD, BUDGET, HORIZONS, WARMUP, PREFIX, LR,
    config, folder, sha, read, write, hashes, ready, inputs, target_path, schedule, prefix_path, NEW)
from .issue33_training import FactorEnv, load_full as load_old_full
from stable_baselines3 import SAC


class ScheduledSAC(SAC):
    """Only change target entropy and Actor LR at the update reached by trial n."""
    def train(self, gradient_steps, batch_size=64):
        self.target_entropy = schedule(self.study_condition, self.num_timesteps)['target_entropy']
        return super().train(gradient_steps, batch_size)

    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        value = schedule(self.study_condition, self.num_timesteps)['actor_lr']
        for group in self.actor.optimizer.param_groups:
            group['lr'] = value


def actual_schedule(agent):
    def lr(opt):
        values = [float(g['lr']) for g in opt.param_groups]
        assert len(set(values)) == 1
        return values[0]
    return dict(target_entropy=float(agent.target_entropy), actor_lr=lr(agent.actor.optimizer),
                critic_lr=lr(agent.critic.optimizer), entropy_lr=lr(agent.ent_coef_optimizer))


from .issue21_training import make_agent as original_agent
from .issue31_training import network_geometry
from .issue14 import effective_hyperparameters, learner_signature
from .issue22_data import policy_statistics
from .issue19_data import metric_row, save_audio
from .constant020_env import episode, account

COUNTERS = ('completed_episodes', 'decision_steps', 'native_blocks', 'native_blocks_completed',
            'silent_episodes', 'nonvoiced_episodes', 'failures', 'integrated_s', 'integrated_completed_s')
AGENT_FIELDS = ('num_timesteps', '_n_updates', '_episode_num', '_last_obs', '_last_episode_starts',
                '_current_progress_remaining', '_total_timesteps', '_num_timesteps_at_start',
                'ep_info_buffer', 'ep_success_buffer')


def make_agent(condition, seed, env):
    cfg = config(condition)
    agent = ScheduledSAC('MlpPolicy', env=env, seed=seed, device='cpu', verbose=0,
        policy_kwargs=dict(net_arch=[128,128]), learning_rate=cfg['learning_rate'],
        gamma=cfg['gamma'], batch_size=cfg['batch_size'], buffer_size=50000,
        learning_starts=WARMUP, train_freq=1, gradient_steps=1, ent_coef=cfg['sac_ent_coef'])
    agent.study_condition = condition
    return agent


def atomic_torch(path, obj):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    with temporary.open('wb') as stream:
        torch.save(obj, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def pack(path, obj):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    temporary.write_bytes(gzip.compress(json.dumps(obj, ensure_ascii=False, allow_nan=False,
        separators=(',', ':')).encode(), mtime=0))
    os.replace(temporary, path)


def inference(agent, condition, target, seed, step):
    return dict(policy=copy.deepcopy(agent.policy.state_dict()),
        log_ent_coef=agent.log_ent_coef.detach().clone(), condition=condition, target=target, seed=seed,
        step=step, source_sha256=hashes(), target_sha256=sha(target_path(target)),
        format='Inference policy/target Critic/entropy; full restart state stored separately')


def load_inference(path):
    import torch
    obj = torch.load(path, map_location='cpu', weights_only=True)
    assert obj['source_sha256'] == hashes() and obj['target_sha256'] == sha(target_path(obj['target']))
    env = FactorEnv(obj['target'], 'D')
    try:
        agent = make_agent(obj['condition'], obj['seed'], env)
    finally:
        env.close()
    agent.policy.load_state_dict(obj['policy'])
    with torch.no_grad():
        agent.log_ent_coef.copy_(obj['log_ent_coef'])
    return agent, obj


def save_full(path, agent, train, evaluation, state):
    """Only between one-action episodes, after the preceding optimizer update."""
    import torch
    before = learner_signature(agent)
    payload = dict(format='issue34-full-restart-v1', source_sha256=hashes(),
        effective_schedule=actual_schedule(agent), study_condition=agent.study_condition,
        policy=agent.policy.state_dict(), log_ent_coef=agent.log_ent_coef.detach().clone(),
        actor_optimizer=agent.actor.optimizer.state_dict(), critic_optimizer=agent.critic.optimizer.state_dict(),
        entropy_optimizer=agent.ent_coef_optimizer.state_dict(), replay_buffer=agent.replay_buffer,
        fields={k: getattr(agent, k) for k in AGENT_FIELDS}, policy_training=agent.policy.training,
        python_rng=random.getstate(), numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
        action_rng=agent.action_space.np_random.bit_generator.state,
        train_rng=train.np_random.bit_generator.state,
        evaluation_rng=evaluation.np_random.bit_generator.state,
        train_counters={k: getattr(train, k) for k in COUNTERS},
        evaluation_counters={k: getattr(evaluation, k) for k in COUNTERS},
        signature=before, state=state)
    atomic_torch(path, payload)
    assert learner_signature(agent) == before, 'Restart save changed learner/RNG'
    return before


def load_full(path, agent, train, evaluation):
    import torch
    obj = torch.load(path, map_location='cpu', weights_only=False)  # our hash-checked local checkpoint
    assert obj['format'] == 'issue34-full-restart-v1' and obj['source_sha256'] == hashes()
    agent.get_env().reset()
    agent.policy.load_state_dict(obj['policy'])
    with torch.no_grad():
        agent.log_ent_coef.copy_(obj['log_ent_coef'])
    agent.actor.optimizer.load_state_dict(obj['actor_optimizer'])
    agent.critic.optimizer.load_state_dict(obj['critic_optimizer'])
    agent.ent_coef_optimizer.load_state_dict(obj['entropy_optimizer'])
    agent.replay_buffer = obj['replay_buffer']
    agent.replay_buffer.device = agent.device
    for k, value in obj['fields'].items():
        setattr(agent, k, value)
    agent.policy.set_training_mode(obj['policy_training'])
    for env, prefix in ((train, 'train'), (evaluation, 'evaluation')):
        for k, value in obj[prefix + '_counters'].items():
            setattr(env, k, value)
        env.np_random.bit_generator.state = obj[prefix + '_rng']
    agent.action_space.np_random.bit_generator.state = obj['action_rng']
    random.setstate(obj['python_rng'])
    np.random.set_state(obj['numpy_rng'])
    torch.set_rng_state(obj['torch_rng'])
    assert obj['study_condition'] == agent.study_condition
    agent.target_entropy = obj['effective_schedule']['target_entropy']
    assert actual_schedule(agent) == obj['effective_schedule'] == schedule(agent.study_condition,agent.num_timesteps)
    assert learner_signature(agent) == obj['signature'], 'Full restart differs before continuation'
    return obj['state']


def restore_prefix(agent, train, evaluation, target, seed):
    source = prefix_path(target, seed)
    old = folder('D',target,seed)
    summary = read(old/'summary.json')
    expected = summary['artifact_sha256'][str(source.relative_to(old))]
    assert sha(source) == expected
    state = load_old_full(source,agent,train,evaluation)
    assert agent.num_timesteps == PREFIX and agent._n_updates == PREFIX-WARMUP
    assert actual_schedule(agent) == schedule(agent.study_condition,PREFIX)
    assert state['trace'] == read(old/'training_trace.json.gz')[:PREFIX]
    assert state['curve'] == read(old/'curve.json.gz')[:17]
    assert learner_signature(agent) == state['curve'][-1]['learner_after']
    assert all(n==PREFIX-WARMUP for n in state['optimizer_steps'].values())
    assert state['replay_checks'] == PREFIX
    assert train.completed_episodes==PREFIX and evaluation.completed_episodes==17
    state['prefix']=dict(path=str(source.relative_to(ROOT)),sha256=expected,
        signature=learner_signature(agent), training_candidates=PREFIX, independent_evaluations=17,
        native_steps=train.native_blocks*100000+evaluation.native_blocks*100000)
    # Preserve the already evaluated selected policy and audio. Its metadata records
    # the original common-prefix source while allowing the new inference loader.
    model = state['selected_model']
    model['reused_prefix_source_sha256'] = model['source_sha256']
    model.update(condition=agent.study_condition,source_sha256=hashes())
    state['condition']=agent.study_condition
    state['schedule_updates']=[]
    state['segments']=[]
    for key in ('total_train_wall_s','total_eval_wall_s','total_artifact_wall_s','total_cpu_s'):
        state[key]=0.
    return state


class PauseRequested(Exception):
    pass


def run_segment(condition, target, seed, stop, output=OUT, *, smoke=False,
                evaluation_every=128, horizon_points=HORIZONS, pause_at=None):
    assert condition in NEW or (smoke and condition=='D')
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import Logger
    torch.set_num_threads(1)
    (inputs(read(OUT / 'preflight/protocol.json')) if smoke else ready())
    path = folder(condition, target, seed, output)
    if (path / 'summary.json').exists():
        summary = read(path / 'summary.json')
        assert summary['source_sha256'] == hashes()
        for name, h in summary['artifact_sha256'].items():
            assert sha(path / name) == h
        return summary
    path.mkdir(parents=True, exist_ok=True)
    train, evaluation = FactorEnv(target, 'D'), FactorEnv(target, 'D')
    agent = make_agent(condition, seed, train)
    agent.get_env().reset()  # seed the fresh physical env without drawing candidates
    effective = json.loads(json.dumps(effective_hyperparameters(agent)))
    previous = read(folder('D',target,seed)/'summary.json')
    assert effective == previous['effective_hyperparameters']
    geometry = network_geometry(agent, 2)
    config_path = path / 'config.json'
    if not config_path.exists():
        assert agent.replay_buffer.size() == 0
        write(config_path, dict(experiment_id=f'w{condition}_{target}_s{seed}', condition=condition, target=target,
            target_uid=f'caseA.map8.{target}', seed=seed, settings=config(condition),
            source_sha256=hashes(), target_sha256=sha(target_path(target)), effective_hyperparameters=effective,
            network_geometry=geometry, smoke=smoke, evaluation_every=evaluation_every,
            horizon_points=list(horizon_points), initial_policy_sha256=learner_signature(agent)['policy_sha256'],
            initial_empty_replay=True, initial_empty_optimizers=True, goal_conditioning=False, transfer=False,
            reused_prefix=str(prefix_path(target,seed).relative_to(ROOT)),prefix_step=PREFIX))
    else:
        old = read(config_path)
        assert old['source_sha256'] == hashes() and old['effective_hyperparameters'] == effective
        assert old['horizon_points'] == list(horizon_points) and old['evaluation_every'] == evaluation_every
    latest = path / 'restart/latest.json'
    resumed = latest.exists()
    if resumed:
        pointer = read(latest)
        assert sha(path / pointer['file']) == pointer['sha256']
        state = load_full(path / pointer['file'], agent, train, evaluation)
    else:
        if any((path / 'restart').glob('state_*.pt')):
            raise RuntimeError('Unpublished restart state preserved; inspect before restarting')
        state = restore_prefix(agent,train,evaluation,target,seed)
        write(path/'prefix_audit.json',dict(passed=True,**state['prefix']))
    start_step = int(agent.num_timesteps)
    assert start_step <= stop <= BUDGET
    start = time.perf_counter()
    cpu = time.process_time()
    eval_wall = artifact_wall = 0.
    hooks = []
    paused = False
    term = [False]
    old_handler = signal.signal(signal.SIGTERM, lambda *_: term.__setitem__(0, True))
    trace, curve = state['trace'], state['curve']
    best, snapshots = state['best'], state['snapshots']

    class FiniteLogger(Logger):
        def record(self, key, value, exclude=None):
            if isinstance(value, (float, int, np.number)):
                if not np.isfinite(value):
                    raise FloatingPointError(f'Nonfinite metric {key}')
                item = state['numeric'].setdefault(key, dict(count=0, minimum=float(value), maximum=float(value)))
                item.update(count=item['count'] + 1, minimum=min(item['minimum'], float(value)),
                            maximum=max(item['maximum'], float(value)))
            return super().record(key, value, exclude)
    agent.set_logger(FiniteLogger(None, []))
    for label, opt in (('actor', agent.actor.optimizer), ('critic', agent.critic.optimizer), ('entropy', agent.ent_coef_optimizer)):
        def pre(opt, args, kwargs, label=label):
            actual = actual_schedule(agent)
            assert actual == schedule(condition,agent.num_timesteps), (label,actual)
            if label=='entropy':
                state['schedule_updates'].append(dict(trial=int(agent.num_timesteps),
                    **actual,alpha_before=float(agent.log_ent_coef.exp().detach())))
            for group in opt.param_groups:
                for p in group['params']:
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        raise FloatingPointError('Nonfinite gradient')
        def post(opt, args, kwargs, label=label):
            state['optimizer_steps'][label] += 1
            for group in opt.param_groups:
                for p in group['params']:
                    if not torch.isfinite(p).all():
                        raise FloatingPointError('Nonfinite parameter')
        hooks.extend((opt.register_step_pre_hook(pre), opt.register_step_post_hook(post)))

    def evaluate(n):
        nonlocal eval_wall
        if curve and curve[-1]['episodes'] == n:
            return
        before = learner_signature(agent)
        tick = time.perf_counter()
        metrics, values = episode(evaluation, agent=agent)
        stats = policy_statistics(agent)
        assert learner_signature(agent) == before
        row = metric_row(metrics, values, n, gradient_updates=int(agent._n_updates),
                         policy_statistics=stats, effective_schedule=actual_schedule(agent), learner_before=before, learner_after=before)
        curve.append(row)
        snapshots['final'] = values
        if 'selected' not in best or row['weighted_loss'] < best['selected']['weighted_loss']:
            best['selected'] = row
            snapshots['selected'] = values
            state['selected_model'] = inference(agent, condition, target, seed, n)
        eval_wall += time.perf_counter() - tick

    def check_replay():
        if len(trace) == state['replay_checks']:
            return
        index = (agent.replay_buffer.pos - 1) % agent.replay_buffer.buffer_size
        row = trace[-1]
        np.testing.assert_array_equal(agent.replay_buffer.actions[index, 0], np.asarray(row['action'], np.float32))
        assert agent.replay_buffer.rewards[index, 0] == np.float32(row['reward'])
        assert agent.replay_buffer.dones[index, 0] == 1 and agent.replay_buffer.timeouts[index, 0] == 0
        np.testing.assert_array_equal(agent.replay_buffer.observations[index, 0], [-1, 0, 0, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(agent.replay_buffer.next_observations[index, 0], [1, 0, 0, 0, 0, 0, 0, 0])
        state['replay_checks'] += 1

    def save_point(n):
        nonlocal artifact_wall
        if n not in horizon_points:
            return
        destination = path / f'points/step_{n:05d}'
        roles = dict(final=curve[-1], selected=best['selected'],
                     training_best_J=best['training_best_J'], training_best_E=best['training_best_E'])
        if destination.exists():
            old = read(destination / 'metrics.json')
            assert old == roles, 'Previously committed horizon differs after restart'
            for role, values in snapshots.items():
                if role not in roles:
                    continue
                with np.load(destination / f'{role}.npz') as z:
                    for k in ('audio', 'actions', 'physical_controls'):
                        np.testing.assert_array_equal(z[k], values[k])
            state['points'][str(n)] = roles
            return
        tick = time.perf_counter()
        stage = path / f'points/.step_{n:05d}.tmp-{os.getpid()}'
        stage.mkdir(parents=True, exist_ok=False)
        for role in roles:
            save_audio(stage / f'{role}.npz', snapshots[role])
        atomic_torch(stage / 'final.pt', inference(agent, condition, target, seed, n))
        atomic_torch(stage / 'selected.pt', state['selected_model'])
        write(stage / 'metrics.json', roles)
        write(stage / 'hashes.json', {p.name: sha(p) for p in stage.iterdir() if p.is_file()})
        os.replace(stage, destination)
        state['points'][str(n)] = roles
        artifact_wall += time.perf_counter() - tick

    def restart(n):
        nonlocal artifact_wall
        tick = time.perf_counter()
        pack(path / 'curve.json.gz', curve)
        pack(path / 'training_trace.json.gz', trace)
        restart_file = path / f'restart/state_{n:05d}.pt'
        if restart_file.exists():
            return
        save_full(restart_file, agent, train, evaluation, state)
        write(latest, dict(file=str(restart_file.relative_to(path)), sha256=sha(restart_file), step=n))
        # Retain requested horizons and the latest two complete generations.
        generations = sorted((path / 'restart').glob('state_*.pt'))
        retained = set(generations[-2:]) | {p for p in generations if int(p.stem.split('_')[1]) in horizon_points}
        retired = read(path / 'restart/retired.json') if (path / 'restart/retired.json').exists() else []
        for old in generations:
            if old not in retained:
                record = dict(old=str(old.relative_to(path)), new=str(restart_file.relative_to(path)),
                    bytes=old.stat().st_size, SHA256=sha(old), replacement_SHA256=sha(restart_file),
                    reason='Temporary restart generation superseded by two verified newer generations; horizon states, all traces and required models retained')
                retired.append(record)
                write(path / 'restart/retired.json', retired)
                old.unlink()
        artifact_wall += time.perf_counter() - tick

    class Observe(BaseCallback):
        def _on_training_start(self):
            self.model._total_timesteps = BUDGET
        def _on_step(self):
            info = self.locals['infos'][0]
            row = dict(episodes=self.num_timesteps, acoustic_error=info['acoustic_error'],
                acoustic_components=info['acoustic_components'], weighted_loss=info['weighted_loss'],
                failed=info['failed'], sustained_voiced=info['sustained_voiced'], generated_silent=info['generated_silent'],
                action=info['applied_action'], physical_controls=info['applied_controls'],
                reward=float(self.locals['rewards'][0]), alpha_before_update=float(agent.log_ent_coef.exp()),
                J0=info["J0"], J_beta=info["J_beta"], P_voice=info["P_voice"],
                initial_random=self.num_timesteps <= WARMUP)
            trace.append(row)
            for role, key in (('training_best_J', 'weighted_loss'), ('training_best_E', 'acoustic_error')):
                if role not in best or row[key] < best[role][key]:
                    best[role] = dict(row)
                    snapshots[role] = {k: v.copy() for k, v in train.last_values.items()}
            return True
        def _on_rollout_start(self):
            check_replay()
            n = int(agent.num_timesteps)
            if n and n % evaluation_every == 0:
                evaluate(n)
                save_point(n)
                write(path / 'progress.json', dict(condition=condition, target=target, seed=seed, step=n,
                    gradient_updates=int(agent._n_updates), elapsed_this_segment_s=time.perf_counter() - start))
            if n and n % 1024 == 0:
                restart(n)
            if pause_at is not None and n == pause_at:
                os.kill(os.getpid(), signal.SIGTERM)
            if term[0]:
                raise PauseRequested()

    try:
        if not resumed:
            restart(PREFIX)
        if start_step < stop:
            agent.learn(total_timesteps=stop - start_step, reset_num_timesteps=False, callback=Observe())
        check_replay()
        if stop % evaluation_every == 0:
            evaluate(stop)
            save_point(stop)
        assert agent.num_timesteps == stop and agent._n_updates == max(0, stop - WARMUP)
        assert all(v == max(0, stop - WARMUP) for v in state['optimizer_steps'].values())
        assert state['replay_checks'] == stop
        assert len(state['schedule_updates']) == stop-PREFIX
        status = 'complete' if stop == BUDGET else 'running'
    except PauseRequested:
        check_replay()
        status = 'paused'
        paused = True
    except Exception as exc:
        failure = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        write(path / f'failure_at_{agent.num_timesteps:05d}.json', failure)
        state['failure'] = failure
        status = 'failed'
    finally:
        state['status'] = status
        elapsed = time.perf_counter() - start
        train_wall = max(0., elapsed - eval_wall - artifact_wall)
        state['total_train_wall_s'] += train_wall
        state['total_eval_wall_s'] += eval_wall
        state['total_artifact_wall_s'] += artifact_wall
        state['total_cpu_s'] += time.process_time() - cpu
        state['segments'].append(dict(start=start_step, end=int(agent.num_timesteps), status=status,
            resumed=resumed, wall_s=elapsed, cpu_s=time.process_time() - cpu,
            training_sounds=int(agent.num_timesteps) - start_step, graceful_sigterm=paused))
        # Last save includes elapsed accounting and all optimizer steps of this segment.
        restart_file = path / f'restart/state_{agent.num_timesteps:05d}_boundary_{len(state["segments"]):03d}.pt'
        save_full(restart_file, agent, train, evaluation, state)
        write(latest, dict(file=str(restart_file.relative_to(path)), sha256=sha(restart_file), step=int(agent.num_timesteps)))
        pack(path / 'curve.json.gz', curve)
        pack(path / 'training_trace.json.gz', trace)
        pack(path / 'schedule_updates.json.gz', state['schedule_updates'])
        result = dict(status=status, condition=condition, target=target, seed=seed, step=int(agent.num_timesteps),
            points=state['points'], training=account(train, state['total_train_wall_s']),
            evaluation=account(evaluation, state['total_eval_wall_s']),
            independent_policy_evaluations=len(curve), optimizer_steps=state['optimizer_steps'],
            replay_checks=state['replay_checks'], numeric_training_metrics=state['numeric'],
            segments=state['segments'], process_cpu_s=state['total_cpu_s'],
            artifact_wall_s=state['total_artifact_wall_s'], effective_hyperparameters=effective,
            network_geometry=geometry, source_sha256=hashes(), target_sha256=sha(target_path(target)), smoke=smoke,
            failure=state.get('failure'), prefix=state['prefix'],
            new_training_candidates=int(agent.num_timesteps)-PREFIX,
            new_evaluations=len(curve)-17,
            new_native_steps=(train.native_blocks+evaluation.native_blocks)*100000-state['prefix']['native_steps'])
        if status == 'complete':
            result['final'] = state['points'][str(BUDGET)]['final']
            result['selected'] = state['points'][str(BUDGET)]['selected']
            result['artifact_sha256'] = {str(p.relative_to(path)): sha(p) for p in path.rglob('*') if p.is_file()}
            write(path / 'summary.json', result)
        else:
            write(path / 'segment_status.json', result)
        for hook in hooks:
            hook.remove()
        signal.signal(signal.SIGTERM, old_handler)
        train.close()
        evaluation.close()
    print(f'w{condition}/{target}/s{seed}: {status} at {agent.num_timesteps}', flush=True)
    return result
