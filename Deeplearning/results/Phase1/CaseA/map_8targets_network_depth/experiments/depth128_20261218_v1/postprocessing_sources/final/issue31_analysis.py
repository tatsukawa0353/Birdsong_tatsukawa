"""Audit saved depth runs, compare paired seeds, and replay new endpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import multiprocessing
from pathlib import Path
import time
import numpy as np
from scipy import signal
from .issue31_data import (ROOT, OUT, BASE, DEPTHS, NEW_DEPTHS, TARGETS, SEEDS,
                           LOW, HIGH, folder, read, write, sha, ready, hashes, target_data)
from .issue30_analysis import metric, csv_write

ROLES = ('final', 'selected', 'posthoc', 'training_best')


def csv_read(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def endpoints():
    data = []
    for d in DEPTHS:
        for t in TARGETS:
            for seed in SEEDS:
                p = folder(d, t, seed) / 'summary.json'
                if p.exists():
                    s = read(p)
                    if s['status'] != 'complete':
                        continue
                    for role in ROLES:
                        row = s[role]
                        if role == 'training_best':
                            row = dict(row, actions=[row['action']])
                        data.append(dict(depth=d, **metric(row, t, seed, role)))
    return data


def tables():
    ready()
    data = endpoints()
    history, reach, accounting, checks, failures = [], [], [], [], []
    for d in DEPTHS:
        for t in TARGETS:
            for seed in SEEDS:
                path = folder(d, t, seed)
                s = read(path / 'summary.json')
                for name, h in s['artifact_sha256'].items():
                    assert sha(path / name) == h, str(path / name)
                if d in NEW_DEPTHS:
                    assert s['source_sha256'] == hashes()
                trace = read(path / 'training_trace.json.gz')
                curve = read(path / 'curve.json.gz')
                truth = TARGETS[t]
                for row in trace:
                    expected = truth.copy()
                    expected[[0, 2, 3]] = LOW + (np.asarray(row['action']) + 1) / 2 * (HIGH - LOW)
                    np.testing.assert_array_equal(row['physical_controls'], expected)
                    assert row['reward'] == float(np.float32(-row['weighted_loss']))
                    if not row['failed']:
                        c = row['acoustic_components']
                        assert row['weighted_loss'] == .75 * c['log_spectral'] + .25 * c['envelope']
                for row in curve:
                    assert row['learner_before'] == row['learner_after']
                    history.append(dict(depth=d, **metric(row, t, seed, 'independent_actor')))
                first = next((r for r in curve if not r['failed'] and r['acoustic_error'] <= .1), None)
                reach.append(dict(depth=d, target=t, seed=seed, reached=first is not None,
                    first_observed_trial=first['episodes'] if first else None, threshold=.1,
                    definition='33 deterministic Actor evaluations; no interpolation'))
                if s['status'] == 'complete':
                    assert len(trace) == 4096 and len(curve) == 33 and s['replay_checks'] == 4096
                    assert [r['episodes'] for r in curve] == list(range(0, 4097, 128))
                    assert s['final'] == curve[-1]
                    assert s['selected'] == min(curve, key=lambda r: r['weighted_loss'])
                    assert s['posthoc'] == min(curve, key=lambda r: r['acoustic_error'])
                    assert all(n == 4080 for n in s['optimizer_steps'].values())
                    assert s['network_geometry']['actor'] == [[8, 128]] + [[128, 128]] * (d - 1)
                else:
                    failures.append(dict(depth=d, target=t, seed=seed, failure=s.get('failure')))
                accounting.append(dict(depth=d, target=t, seed=seed, status=s['status'],
                    training_sounds=s['training']['episodes'], evaluation_sounds=s['evaluation']['episodes'],
                    training_wall_s=s['training']['wall_s'], evaluation_wall_s=s['evaluation']['wall_s'],
                    elapsed_s=s['elapsed_s'], cpu_s=s['process_cpu_s'],
                    native_steps_attempted=s['training']['native_steps_attempted'] + s['evaluation']['native_steps_attempted'],
                    native_steps_completed=s['training']['native_steps_completed'] + s['evaluation']['native_steps_completed'],
                    actor_updates=s['optimizer_steps']['actor'], critic_updates=s['optimizer_steps']['critic'],
                    entropy_updates=s['optimizer_steps']['entropy']))
                checks.append(dict(depth=d, target=t, seed=seed, transitions=len(trace),
                    sustained_training_candidates=sum(r['sustained_voiced'] for r in trace),
                    sustained_actor_evaluations=sum(r['sustained_voiced'] for r in curve),
                    training_min_E_total=min(r['acoustic_error'] for r in trace), passed=True))
    summaries = []
    for d in DEPTHS:
        for t in TARGETS:
            for role in ROLES:
                rows = [r for r in data if (r['depth'], r['target'], r['role']) == (d, t, role)]
                row = dict(depth=d, target=t, role=role, n=len(rows),
                    sustained=sum(r['voiced'] for r in rows), silent=sum(r['generated_silent'] for r in rows),
                    threshold_count=sum(r['E_total'] <= .1 and not r['failed'] for r in rows))
                for key in ('E_spec', 'E_env', 'E_total', 'J', 'epsilon_l', 'ps', 'f0_l',
                            'delta_epsilon_l', 'delta_ps', 'delta_f0_l'):
                    row[key + '_mean'] = float(np.mean([r[key] for r in rows])) if len(rows) == 3 else None
                    row[key + '_sample_sd'] = float(np.std([r[key] for r in rows], ddof=1)) if len(rows) == 3 else None
                summaries.append(row)
    lookup = {(r['depth'], r['target'], r['seed'], r['role']): r for r in data}
    paired = []
    for row in data:
        if row['depth'] == 2:
            continue
        base = lookup[2, row['target'], row['seed'], row['role']]
        paired.append(dict(depth=row['depth'], target=row['target'], seed=row['seed'], role=row['role'],
            **{'delta_' + k: row[k] - base[k] for k in ('E_total', 'E_spec', 'E_env', 'J', 'epsilon_l', 'ps', 'f0_l')},
            baseline_E_total=base['E_total'], E_total=row['E_total'],
            baseline_sustained=base['voiced'], sustained=row['voiced']))
    overall = []
    for d in DEPTHS:
        for role in ('final', 'selected'):
            rows = [r for r in data if (r['depth'], r['role']) == (d, role)]
            target_stats = [r for r in summaries if (r['depth'], r['role']) == (d, role)]
            complete = len(rows) == 24
            per_seed = [float(np.mean([r['E_total'] for r in rows if r['seed'] == seed])) for seed in SEEDS]
            worst = max(target_stats, key=lambda r: r['E_total_mean']) if complete else None
            hit = [r for r in reach if r['depth'] == d]
            overall.append(dict(depth=d, role=role, n=len(rows), expected_n=24,
                E_total_mean=float(np.mean(per_seed)) if complete else None,
                E_total_seedmean_sample_sd=float(np.std(per_seed, ddof=1)) if complete else None,
                E_total_per_seed_across_8=per_seed, worst_target=worst['target'] if worst else None,
                worst_target_mean=worst['E_total_mean'] if worst else None,
                maximum_individual_error=max(r['E_total'] for r in rows) if rows else None,
                sustained=sum(r['voiced'] for r in rows), threshold_count=sum(r['E_total'] <= .1 for r in rows),
                all_seed_threshold_targets=sum(r['threshold_count'] == 3 for r in target_stats),
                ever_threshold_count=sum(r['reached'] for r in hit),
                first_hit_steps=[r['first_observed_trial'] for r in hit if r['reached']] if role == 'final' else []))
    for name, rows in [('endpoints', data), ('target_role_summary', summaries), ('learning_curves', history),
                       ('first_arrival', reach), ('paired_deltas', paired), ('run_accounting', accounting)]:
        csv_write(OUT / f'{name}.csv', rows)
    write(OUT / 'overall_summary.json', overall)
    write(OUT / 'training_audit.json', dict(passed=not failures, runs=checks,
        transitions_checked=sum(r['transitions'] for r in checks),
        new_transitions_checked=sum(r['transitions'] for r in checks if r['depth'] in NEW_DEPTHS),
        independent_evaluations=len(history), failed_runs=failures, new_native_sounds=0,
        evaluation_input_dim=8, teacher_replay_transitions=0, baseline_retraining=False))


def replay_one(job):
    import torch
    from .issue31_training import load_checkpoint
    from .issue30_env import MapTargetEnv
    from .constant020_env import episode, account
    d, t, seed = job
    torch.set_num_threads(1)
    path = folder(d, t, seed)
    s = read(path / 'summary.json')
    audit_path = OUT / f'audit/replay_d{d}_{t}_s{seed}.json'
    if audit_path.exists():
        previous = read(audit_path)
        assert previous['passed'] and previous['summary_sha256'] == sha(path / 'summary.json')
        for name, h in s['artifact_sha256'].items():
            assert sha(path / name) == h
        return previous
    env = MapTargetEnv(t)
    checks = []
    tick = time.perf_counter()
    try:
        for role in ROLES:
            if role == 'training_best':
                metrics, values = episode(env, action=s[role]['action'])
            else:
                agent, meta = load_checkpoint(path / f'{role}.pt')
                assert meta['depth'] == d and meta['step'] == s[role]['episodes']
                metrics, values = episode(env, agent=agent)
            assert metrics['weighted_loss'] == s[role]['weighted_loss']
            assert metrics['acoustic_error'] == s[role]['acoustic_error']
            with np.load(path / f'{role}.npz') as z:
                for key in ('audio', 'actions', 'physical_controls'):
                    np.testing.assert_array_equal(z[key], values[key])
            checks.append(dict(role=role, passed=True, bit_exact=True))
        result = dict(depth=d, target=t, seed=seed, passed=True, checks=checks,
                      summary_sha256=sha(path / 'summary.json'),
                      accounting=account(env, time.perf_counter() - tick))
        write(OUT / f'audit/replay_d{d}_{t}_s{seed}.json', result)
        return result
    finally:
        env.close()


def replays(workers=24, depths=NEW_DEPTHS):
    ready()
    tick = time.perf_counter()
    jobs = [(d, t, s) for d in depths for t in TARGETS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        data = list(pool.map(replay_one, jobs))
    audit_name = 'replay_audit.json' if tuple(depths) == NEW_DEPTHS else 'replay_audit_depth' + '_'.join(map(str, depths)) + '.json'
    write(OUT / audit_name, dict(passed=all(r['passed'] for r in data), runs=len(data),
        sounds=sum(r['accounting']['episodes'] for r in data), wall_s=time.perf_counter() - tick,
        native_steps_attempted=sum(r['accounting']['native_steps_attempted'] for r in data),
        native_steps_completed=sum(r['accounting']['native_steps_completed'] for r in data),
        baseline_replay_reference=str((BASE / 'replay_audit.json').relative_to(ROOT))))


def structure(audio, target_peak):
    """Descriptive saved-signal checks, never used in the loss or F0 definition."""
    y = np.asarray(audio, np.float64)
    steady = y[2000:] - np.mean(y[2000:])  # .04..20s, fixed before inspection
    f, p = signal.welch(steady, fs=50000, nperseg=len(steady), noverlap=0, window='hann')
    peaks, _ = signal.find_peaks(p, prominence=max(float(p.max()) * .01, 1e-30))
    peaks = sorted((i for i in peaks if 250 <= f[i] <= 10000), key=lambda i: p[i], reverse=True)[:12]
    ac = signal.correlate(steady, steady, mode='full', method='fft')[len(steady) - 1:]
    ac = ac / max(float(ac[0]), 1e-30)
    lags, _ = signal.find_peaks(ac)
    lags = sorted((int(i) for i in lags if 50000 / 3500 <= i <= 50000 / 250), key=lambda i: ac[i], reverse=True)[:5]
    return dict(ROI_s=[.04, .2], psd_bin_Hz=float(f[1] - f[0]),
        strongest_spectral_peaks_Hz=[float(f[i]) for i in peaks],
        spectral_peak_relative_power=[float(p[i] / max(p.max(), 1e-30)) for i in peaks],
        AC_peak_frequency_candidates_Hz=[50000 / i for i in lags],
        AC_peak_correlations=[float(ac[i]) for i in lags],
        late_AC_RMS_over_target_peak=float(np.std(y[-1000:]) / max(target_peak, 1e-8)),
        caution='Peak lists do not identify a unique fundamental or prove period doubling.')


def feature_one(t, baseline_only=False, depths=DEPTHS):
    from .issue30_features import features, provenance
    definition = dict(module_sha256=sha(ROOT / 'issue30_features.py'), legacy=provenance())
    old = csv_read(BASE / 'acoustic_features.csv')
    target, _ = target_data(t)
    peak = float(abs(target).max())
    tf = next(r['features'] for r in read(BASE / 'targets/diagnostics.json')['targets'] if r['target'] == t)
    data = [dict(depth=0, target=t, seed=None, role='Target', **tf)]
    diagnostics = [dict(depth=0, target=t, seed=None, role='Target', **structure(target, peak))]
    for d in ((2,) if baseline_only else depths):
        for seed in SEEDS:
            for role in ('final', 'selected'):
                path = folder(d, t, seed) / f'{role}.npz'
                with np.load(path) as z:
                    y = z['audio']
                if d == 2:
                    source = next(r for r in old if (r['target'], r['seed'], r['role']) == (t, str(seed), role))
                    feat = {k: (None if v == '' else float(v) if k not in ('legacy_status', 'f0_unavailable_reason') else v)
                            for k, v in source.items() if k not in ('target', 'seed', 'role') and not k.startswith('delta_')}
                else:
                    digest = sha(path)
                    cache = OUT / f'audit/feature_cache/{digest}.json'
                    if cache.exists():
                        saved = read(cache)
                        assert saved['input_npz_sha256'] == digest and saved['definition'] == definition
                        feat = saved['features']
                    else:
                        feat = features(y)
                        feat.pop('current_auxiliary', None)
                        write(cache, dict(input_npz_sha256=digest, definition=definition, features=feat))
                data.append(dict(depth=d, target=t, seed=seed, role=role, **feat))
                diagnostics.append(dict(depth=d, target=t, seed=seed, role=role, **structure(y, peak)))
    for row in data:
        row.pop('current_auxiliary', None)
        row['SE_zero_gate_flag'] = row['SE'] == 0
        row['SE_zero_reason'] = 'Legacy gate/invalid/silence return; not a measured zero entropy' if row['SE'] == 0 else None
        row['F0_valid'] = row['legacy_status'] == 'OK' and row['f0_Hz'] is not None
        row['SCI_valid'] = row['SCI'] is not None
        row['HNR_valid'] = row['legacy_HNR_dB'] is not None
        for key in ('SE', 'f0_Hz', 'legacy_HNR_dB', 'SCI'):
            row['delta_' + key] = row[key] - tf[key] if row[key] is not None and tf[key] is not None else None
    return data, diagnostics


def acoustic_features(workers=6, baseline_only=False, depths=DEPTHS):
    data, diagnostics = [], []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(feature_one, t, baseline_only, depths) for t in TARGETS]
        for f in as_completed(futures):
            rows, checks = f.result()
            data.extend(rows)
            diagnostics.extend(checks)
    data.sort(key=lambda r: (r['target'], r['depth'], r['role'], -1 if r['seed'] is None else r['seed']))
    tag = 'baseline_' if baseline_only else '' if tuple(depths) == DEPTHS else 'depth' + '_'.join(str(d) for d in depths if d != 2) + '_'
    csv_write(OUT / f'{tag}acoustic_features.csv', data)
    write(OUT / f'{tag}signal_diagnostics.json', diagnostics)
    write(OUT / f'{tag}feature_audit.json', dict(passed=True, rows=len(data), native_sounds=0,
        reused_baseline_features=True, identical_legacy_definition=True,
        unavailable=[dict(depth=r['depth'], target=r['target'], seed=r['seed'], role=r['role'],
                          reason=r['f0_unavailable_reason']) for r in data if not r['F0_valid']],
        SE_zero_flags=sum(r['SE_zero_gate_flag'] for r in data)))


def protection():
    before = read(OUT / 'protected_before.json')
    bad = []
    for row in before['files']:
        path = ROOT / row['path']
        link = path.readlink().as_posix() if path.is_symlink() else None
        if not path.is_file() or link != row['symlink'] or sha(path) != row['sha256']:
            bad.append(row['path'])
    original = (OUT / 'results_README_before.txt').read_bytes()
    assert (ROOT / 'results/README.md').read_bytes().startswith(original)
    result = dict(passed=not bad, files_checked=len(before['files']), changed_or_missing=bad,
                  symlinks_checked=sum(r['symlink'] is not None for r in before['files']),
                  original_README_prefix_preserved=True, baseline_retraining=False, new_native_sounds=0)
    write(OUT / 'protection_audit.json', result)
    assert not bad, bad[:10]
    return result


def accounting():
    execution = read(OUT / 'execution.json')
    replay = read(OUT / 'replay_audit.json')
    smoke = read(OUT / 'preflight/smoke_execution.json')
    smoke_replay = read(OUT / 'preflight/smoke_replays.json')
    preflight = smoke['training_sounds'] + smoke['evaluation_sounds'] + smoke_replay['native_sounds']
    research = execution['training_candidates'] + execution['independent_evaluations'] + replay['sounds']
    actual = [read(folder(d, t, s) / 'summary.json') for d in NEW_DEPTHS for t in TARGETS for s in SEEDS]
    smokes = [read(folder(d, 'T6', 0, OUT / 'preflight/smoke') / 'summary.json') for d in NEW_DEPTHS]
    totals = {key: sum(r[part][key] for r in actual + smokes for part in ('training', 'evaluation'))
              + replay[key] + sum(r[key] for r in smoke_replay['accounting'])
              for key in ('native_steps_attempted', 'native_steps_completed')}
    interrupted = read(OUT / 'execution_recovery.json')
    interrupted_lower = interrupted['training_sound_lower_bound'] + interrupted['evaluation_sound_lower_bound']
    write(OUT / 'accounting.json', dict(research=execution, endpoint_replay=replay,
        preflight_native_sounds=preflight, total_native_sounds=research + preflight,
        baseline_training_sounds=0, target_generation_sounds=0, **totals,
        nominal_steps_if_all_complete=(research + preflight) * 2000000,
        interrupted_attempts=dict(count=interrupted['interrupted_attempts'],
            completed_sound_lower_bound=interrupted_lower,
            completed_sound_nominal_upper_bound=interrupted['nominal_completed_sound_upper_bound'],
            exact_sound_and_native_step_total_unknown=True,
            excluded_from_scientific_comparison=True),
        all_execution_completed_sound_lower_bound=research + preflight + interrupted_lower,
        process_cpu_s=sum(r['process_cpu_s'] for r in actual),
        training_and_evaluation_wall_sum_s=sum(r['elapsed_s'] for r in actual),
        note='total_native_sounds/native_steps cover the successful protocol plus smokes. Interrupted work is additionally recorded with bounds; exact all-execution native steps are unknown. Parallel wall time is execution.wall_s; process-time sum is not elapsed time.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('tables', 'replays', 'features', 'baseline_features', 'protection', 'accounting'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--depths', nargs='+', type=int, choices=NEW_DEPTHS, default=list(NEW_DEPTHS))
    args = parser.parse_args()
    if args.stage == 'replays':
        replays(args.workers, tuple(args.depths))
    elif args.stage in ('features', 'baseline_features'):
        acoustic_features(args.workers, baseline_only=args.stage == 'baseline_features', depths=(2, *args.depths))
    else:
        globals()[args.stage]()
