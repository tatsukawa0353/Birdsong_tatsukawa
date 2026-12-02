"""Preregistered 12-run SAC training and independent 64-action evaluations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np

from .issue29_data import (ROOT, OUT, PRIOR, IDS, SEEDS, CONFIG, HORIZON,
                           folder, fixed_start, ready, hashes, sha, write, pack,
                           TARGET, read, check_inputs)
from .issue29_env import IncrementalEnv
from .issue29_agent import make_agent, observer_signature


def rollout(agent, env):
    """Every point is measured; keep full numeric paths and hash every wave."""
    old_mode = agent.policy.training
    obs, _ = env.reset()
    points = [dict(env.last_initial)]
    initial = env.current['audio'].copy()
    best_audio = initial.copy()
    best_index = 0
    try:
        for _ in range(HORIZON):
            action = agent.predict(obs, deterministic=True)[0]
            obs, _, terminal, truncated, info = env.step(action)
            points.append(dict(info))
            if info['J'] < points[best_index]['J']:
                best_index = len(points) - 1
                best_audio = env.current['audio'].copy()
        assert terminal and not truncated and len(points) == 65
        if env.condition.startswith('B'):
            assert abs(sum(p['reward'] for p in points[1:]) - (points[0]['J'] - points[-1]['J'])) < 1e-8
        return points, dict(initial_audio=initial, audio=env.current['audio'].copy(),
                            best_audio=best_audio, best_step=best_index,
                            theta=np.array([p['theta'] for p in points]),
                            observations=np.array([p['observation'] for p in points], np.float32),
                            actions=np.array([p['action'] for p in points[1:]], np.float32),
                            metrics=np.array([[p[k] for k in ('E_spec', 'E_env', 'E_total', 'J')] for p in points]),
                            rewards=np.array([p['reward'] for p in points[1:]]), sample_rate=50000)
    finally:
        agent.policy.set_training_mode(old_mode)


def save_checkpoint(path, agent, condition, seed, step):
    import torch
    torch.save(dict(policy=agent.policy.state_dict(), log_ent_coef=agent.log_ent_coef.detach().clone(),
                    condition=condition, seed=seed, step=step, target_sha256=sha(TARGET),
                    source_sha256=hashes(), observation_dim=6, command_dim=3,
                    format='Inference policy/target-Critic/entropy weights; no Replay or optimizer resume state'), path)


def load_checkpoint(path):
    import torch
    from .issue29_data import TARGET
    saved = torch.load(path, map_location='cpu', weights_only=True)
    assert saved['target_sha256'] == sha(TARGET) and saved['source_sha256'] == hashes()
    env = IncrementalEnv(saved['condition'], saved['seed'], fixed_initial=fixed_start(saved['condition']))
    try:
        agent = make_agent(saved['condition'], saved['seed'], env, audited=False)
        agent.policy.load_state_dict(saved['policy'])
        with torch.no_grad():
            agent.log_ent_coef.copy_(saved['log_ent_coef'])
    finally:
        env.close()
    return agent, saved


def geometry(agent):
    import torch
    def linear(m):
        return [[x.in_features, x.out_features] for x in m.modules() if isinstance(x, torch.nn.Linear)]
    a = linear(agent.actor.latent_pi)
    q = [linear(x) for x in agent.critic.q_networks]
    assert a == [[6,128],[128,128]] and q == [[[9,128],[128,128],[128,1]]] * 2
    assert linear(agent.actor.mu) == linear(agent.actor.log_std) == [[128,3]]
    return dict(actor_hidden=a, critic=q, actor_parameters=sum(p.numel() for p in agent.actor.parameters()),
                critic_parameters=sum(p.numel() for p in agent.critic.parameters()))


def run_one(condition, seed, output=OUT, *, smoke=False):
    import torch
    from stable_baselines3.common.logger import Logger
    from .issue14 import effective_hyperparameters
    from .issue25_agent import assert_lrs, numerical_check
    torch.set_num_threads(1)
    output = Path(output)
    manifest = (check_inputs(read(OUT/'preflight/protocol.json')) if smoke else ready())
    budget = 64 if smoke else CONFIG['steps']
    interval = 64 if smoke else CONFIG['eval_every']
    path = folder(condition, seed, output)
    # No silent resume, overwriting, or replacement of failed runs.
    if path.exists():
        raise FileExistsError(f'Completed/partial run is immutable: {path}')
    path.mkdir(parents=True)
    (path/'checkpoints').mkdir()
    (path/'evaluations').mkdir()
    started = time.perf_counter()
    cpu = time.process_time()
    train = IncrementalEnv(condition, seed, budget=budget)
    evaluation = IncrementalEnv(condition, seed, fixed_initial=fixed_start(condition))
    eval_wall = 0.
    checkpoints = []
    supplemental = []
    updates = []
    hooks = []
    counts = dict(actor=0, critic=0, entropy=0)
    maxima = {}
    evaluation_checks = []
    agent = None
    status = 'failed'
    failure = None
    try:
        agent = make_agent(condition, seed, train)
        actual = json.loads(json.dumps(effective_hyperparameters(agent)))
        reference = json.loads((PRIOR/f'runs/B/seed_{0 if smoke else seed}/config.json').read_text())['effective_hyperparameters']
        normalized = dict(actual, seed=reference['seed'])
        assert normalized == reference, 'A #26 optimizer/algorithm setting changed'
        net = geometry(agent)
        assert_lrs(agent, 3e-4)
        write(path/'config.json', dict(condition=condition, seed=seed, smoke=smoke, budget=budget,
                                      settings=CONFIG, effective_hyperparameters=actual, network=net,
                                      initial_sequence_sha256=manifest['initial_sequence_sha256'],
                                      source_sha256=hashes()))

        class DiagnosticLogger(Logger):
            def record(self, key, value, exclude=None):
                if isinstance(value, (int, float, np.number)) and not np.isfinite(value):
                    raise FloatingPointError(f'Nonfinite optimizer metric:{key}')
                if key.startswith('train/') and isinstance(value, (int, float, np.number)):
                    if not updates or updates[-1]['trial'] != agent.num_timesteps:
                        updates.append(dict(trial=agent.num_timesteps))
                    updates[-1][key[6:]] = float(value)
                return super().record(key, value, exclude)
        agent.set_logger(DiagnosticLogger(None, []))
        for name, opt in (('actor', agent.actor.optimizer), ('critic', agent.critic.optimizer),
                          ('entropy', agent.ent_coef_optimizer)):
            def before(opt, args, kwargs, name=name):
                assert_lrs(agent, 3e-4)
                values = numerical_check(opt, gradients=True)
                for key, value in values.items():
                    maxima[name+'_'+key] = max(maxima.get(name+'_'+key, 0.), value)
            def after(opt, args, kwargs, name=name):
                counts[name] += 1
                numerical_check(opt)
            hooks.extend([opt.register_step_pre_hook(before), opt.register_step_post_hook(after)])

        def evaluate(n):
            nonlocal eval_wall
            before = observer_signature(agent, train)
            tick = time.perf_counter()
            points, waves = rollout(agent, evaluation)
            eval_wall += time.perf_counter() - tick
            assert observer_signature(agent, train) == before, 'Evaluation mutated learner/Replay/RNG/initial sequence'
            evaluation_checks.append(dict(step=n, passed=True, signature=before))
            stem = f'step_{n:04d}'
            pack(path/f'evaluations/{stem}.json.gz', points)
            np.savez_compressed(path/f'evaluations/{stem}.npz', **waves)
            save_checkpoint(path/f'checkpoints/{stem}.pt', agent, condition, seed, n)
            checkpoints.append(dict(step=n, terminal=points[-1], best=points[int(waves['best_step'])],
                                    best_step=int(waves['best_step']), initial=points[0],
                                    optimizer_steps=dict(counts), gradient_updates=int(agent._n_updates)))

        evaluate(0)
        def after_update(n):
            if n % 64 == 0:
                write(path/'progress.json', dict(condition=condition, seed=seed, step=n,
                                                training=train.accounting(), evaluations=evaluation.accounting(),
                                                optimizer_steps=counts, elapsed_s=time.perf_counter()-started))
            if n % interval == 0:
                evaluate(n)
        agent.after_update = after_update
        learning_tick = time.perf_counter()
        agent.learn(total_timesteps=budget)
        learn_wall = time.perf_counter() - learning_tick
        assert train.actions_taken == budget and train.initial_sounds == budget//64
        assert train.episodes_completed == budget//64 and train.suppressed_resets == 1
        assert all(v == budget-16 for v in counts.values()) and agent._n_updates == budget-16
        assert len(agent.transition_log) == budget and len(checkpoints) == budget//interval+1
        selected = min(checkpoints, key=lambda r:r['terminal']['J'])
        posthoc = min(checkpoints, key=lambda r:r['terminal']['E_total'])
        roles = dict(final=checkpoints[-1]['step'], selected=selected['step'], posthoc=posthoc['step'])
        for role, n in roles.items():
            (path/f'{role}.pt').symlink_to(f'checkpoints/step_{n:04d}.pt')
        np.savez_compressed(path/'training_best.npz', audio=train.best_training_audio,
                            theta=np.array(train.best_training['theta']), sample_rate=50000)
        if not smoke:
            for kind in ('low','high') + (('common',) if condition.endswith('2') else ()):
                extra = IncrementalEnv(condition, seed, fixed_initial=fixed_start(condition, kind))
                try:
                    before = observer_signature(agent, train)
                    tick = time.perf_counter()
                    points, waves = rollout(agent, extra)
                    eval_wall += time.perf_counter() - tick
                    assert observer_signature(agent, train) == before
                    pack(path/f'evaluations/final_{kind}.json.gz', points)
                    np.savez_compressed(path/f'evaluations/final_{kind}.npz', **waves)
                    supplemental.append(dict(initial_kind=kind, terminal=points[-1], best=points[int(waves['best_step'])],
                                             best_step=int(waves['best_step']), accounting=extra.accounting()))
                finally:
                    extra.close()
        status = 'complete'
        result = dict(status=status, condition=condition, seed=seed, smoke=smoke, roles=roles,
                      checkpoints=checkpoints, supplemental=supplemental, training_best=train.best_training,
                      learning_wall_including_eval_s=learn_wall, evaluation_wall_s=eval_wall,
                      effective_hyperparameters=actual, network=net)
    except Exception as exc:
        import traceback
        failure = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        write(path/'failure.json', failure)
        result = dict(status='failed', condition=condition, seed=seed, smoke=smoke, failure=failure,
                      checkpoints=checkpoints, supplemental=supplemental)
    finally:
        for hook in hooks:
            hook.remove()
        if agent is not None:
            pack(path/'training_trace.json.gz', agent.transition_log)
        pack(path/'episode_initials.json.gz', train.initial_log)
        pack(path/'updates.json.gz', updates)
        pack(path/'evaluation_state_checks.json.gz', evaluation_checks)
        result.update(training=train.accounting(), evaluation=evaluation.accounting(), optimizer_steps=counts,
                      numerical_maxima=maxima, elapsed_s=time.perf_counter()-started,
                      process_cpu_s=time.process_time()-cpu, source_sha256=hashes(),
                      artifact_sha256={str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file()})
        write(path/'summary.json', result)
        train.close()
        evaluation.close()
    print(json.dumps(dict(condition=condition, seed=seed, status=status, steps=result['training']['actions'],
                          final_E=result.get('checkpoints', [{}])[-1].get('terminal', {}).get('E_total'), failure=failure)), flush=True)
    return result


def train_all(workers=12):
    ready()
    if (OUT/'execution.json').exists() or (OUT/'runs').exists():
        raise FileExistsError('No restart or resampling of registered research runs')
    tick = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {pool.submit(run_one, c, s): (c, s) for c in IDS for s in SEEDS}
        for future in as_completed(futures):
            c, s = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                write(folder(c,s)/'driver_failure.json', dict(type=type(exc).__name__, message=str(exc)))
                results.append(dict(condition=c,seed=s,status='driver_failed'))
    write(OUT/'execution.json', dict(registered_runs=12, complete_runs=sum(r['status']=='complete' for r in results),
                                    failed_runs=sum(r['status']!='complete' for r in results),
                                    training_actions=sum(r.get('training',{}).get('actions',0) for r in results),
                                    initial_sounds=sum(r.get('training',{}).get('initial_sounds',0) for r in results),
                                    midpoint_evaluation_sounds=sum(r.get('evaluation',{}).get('sounds',0) for r in results),
                                    supplemental_sounds=sum(x['accounting']['sounds'] for r in results for x in r.get('supplemental',[])),
                                    wall_s=time.perf_counter()-tick, conditions=IDS, seeds=SEEDS,
                                    failures=[dict(condition=r['condition'],seed=r['seed'],failure=r.get('failure')) for r in results if r['status']!='complete']))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=12)
    train_all(p.parse_args().workers)
