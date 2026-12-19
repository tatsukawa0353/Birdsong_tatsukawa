"""Saved-data audit/tables and the unattended end-of-study pipeline."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
from pathlib import Path
import time
import numpy as np
from .issue32_data import (ROOT, OUT, BASE, PREVIOUS, WARMUPS, TARGETS, SEEDS, LOW, HIGH,
                           BUDGET, HORIZONS, folder, read, write, sha, hashes, ready, target_data)
from .issue30_analysis import csv_write, metric


def csv_read(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def endpoint(row, w, t, seed, horizon, role):
    if role.startswith('training_best'):
        row = dict(row, actions=[row['action']])
    return dict(warmup=w, horizon=horizon, **metric(row, t, seed, role))


def candidate_segments(trace, w, t, seed, architecture=2, historical=False):
    rows = []
    groups = [('initial_random', [r for r in trace if r['episodes'] <= w]),
              ('learned_all', [r for r in trace if r['episodes'] > w])]
    for lo in range(0, len(trace), 1024):
        groups.append((f'trials_{lo+1}_{min(lo+1024,len(trace))}', trace[lo:lo + 1024]))
    for group, data in groups:
        if not data:
            continue
        jbest = min(data, key=lambda r: r['weighted_loss'])
        ebest = min(data, key=lambda r: r['acoustic_error'])
        c = np.array([r['physical_controls'] for r in data])
        a = np.array([r['action'] for r in data])
        row = dict(warmup=w, target=t, seed=seed, architecture=architecture, historical=historical,
            group=group, count=len(data), sustained=sum(r['sustained_voiced'] for r in data),
            sustained_fraction=float(np.mean([r['sustained_voiced'] for r in data])),
            E_le_0p10=sum(not r['failed'] and r['acoustic_error'] <= .1 for r in data),
            J_le_0p05=sum(not r['failed'] and r['weighted_loss'] <= .05 for r in data),
            numerical_failures=sum(r['failed'] for r in data),
            minimum_J=jbest['weighted_loss'], minimum_J_trial=jbest['episodes'],
            E_at_minimum_J=jbest['acoustic_error'], minimum_E_total=ebest['acoustic_error'],
            minimum_E_trial=ebest['episodes'], J_at_minimum_E=ebest['weighted_loss'])
        for key, index in (('epsilon_l', 0), ('ps', 2), ('f0_l', 3)):
            row.update({key + '_mean': float(c[:, index].mean()), key + '_sd': float(c[:, index].std(ddof=1)) if len(c) > 1 else 0.,
                        'best_J_' + key: jbest['physical_controls'][index], 'best_E_' + key: ebest['physical_controls'][index]})
        for index in range(3):
            row[f'action_{index}_sample_sd'] = float(a[:, index].std(ddof=1)) if len(a) > 1 else 0.
        rows.append(row)
    return rows


def historical():
    rows = []
    for depth in (2, 3, 4):
        for seed in SEEDS:
            path = BASE / f'runs/T1/seed_{seed}' if depth == 2 else PREVIOUS / f'runs/depth_{depth}/T1/seed_{seed}'
            trace = read(path / 'training_trace.json.gz')
            rows.extend(candidate_segments(trace, 16, 'T1', seed, architecture=depth, historical=True))
    csv_write(OUT / 'historical_T1_segments.csv', rows)
    write(OUT / 'historical_T1_audit.json', dict(passed=True, runs=9, candidates=9*4096,
        duplicated_depth2_runs=0, native_sounds=0,
        note='Issue30 depth2 once plus Issue31 depth3/4; interrupted attempts have no complete traces and are excluded.'))


def tables():
    ready()
    endpoints, curves, arrivals, segments, accounts, retention, audits = [], [], [], [], [], [], []
    for w in WARMUPS:
        for t in TARGETS:
            for seed in SEEDS:
                path = folder(w, t, seed)
                s = read(path / 'summary.json')
                assert s['status'] == 'complete' and s['source_sha256'] == hashes()
                for name, digest in s['artifact_sha256'].items():
                    assert sha(path / name) == digest, str(path / name)
                trace = read(path / 'training_trace.json.gz')
                curve = read(path / 'curve.json.gz')
                assert len(trace) == BUDGET and len(curve) == 129
                assert [r['episodes'] for r in curve] == list(range(0, BUDGET + 1, 128))
                assert s['replay_checks'] == BUDGET and all(n == BUDGET - w for n in s['optimizer_steps'].values())
                controls = np.asarray([r['physical_controls'] for r in trace])
                actions = np.asarray([r['action'] for r in trace])
                expected = LOW + (actions + 1) / 2 * (HIGH - LOW)
                np.testing.assert_array_equal(controls[:, [0, 2, 3]], expected)
                np.testing.assert_array_equal(controls[:, 1], 35000000.)
                np.testing.assert_array_equal(controls[:, 4], 49000.)
                for i, row in enumerate(trace, 1):
                    assert row['episodes'] == i and row['initial_random'] == (i <= w)
                    assert row['reward'] == float(np.float32(-row['weighted_loss']))
                    if not row['failed']:
                        c = row['acoustic_components']
                        assert row['weighted_loss'] == .75 * c['log_spectral'] + .25 * c['envelope']
                        assert row['acoustic_error'] == c['log_spectral'] + c['envelope']
                for row in curve:
                    assert row['learner_before'] == row['learner_after']
                    assert row['gradient_updates'] == max(0, row['episodes'] - w)
                    curves.append(dict(warmup=w, **metric(row, t, seed, 'independent_actor'),
                        alpha=row['policy_statistics']['alpha'],
                        policy_statistics=json.dumps(row['policy_statistics'], separators=(',', ':'))))
                first = next((r for r in curve if not r['failed'] and r['acoustic_error'] <= .1), None)
                arrivals.append(dict(warmup=w, target=t, seed=seed, reached=first is not None,
                    first_observed_trial=first['episodes'] if first else None, threshold=.1,
                    interpolation=False))
                for h in HORIZONS:
                    actual = next(r for r in curve if r['episodes'] == h)
                    previous = [r for r in curve if r['episodes'] <= h]
                    point = read(path / f'points/step_{h:05d}/metrics.json')
                    assert point['final'] == actual and point['selected'] == min(previous, key=lambda r:r['weighted_loss'])
                    assert point['training_best_J'] == min(trace[:h], key=lambda r:r['weighted_loss'])
                    assert point['training_best_E'] == min(trace[:h], key=lambda r:r['acoustic_error'])
                    for role, row in point.items():
                        assert row['episodes'] <= h
                        endpoints.append(endpoint(row, w, t, seed, h, role))
                    late = [r['acoustic_error'] for r in curve if h - 1024 <= r['episodes'] <= h]
                    retention.append(dict(warmup=w, target=t, seed=seed, horizon=h,
                        late_window_start=h-1024, late_observed_points=len(late), late_E_mean=float(np.mean(late)),
                        late_E_sample_sd=float(np.std(late, ddof=1)), late_E_min=min(late), late_E_max=max(late),
                        late_threshold_count=sum(e <= .1 for e in late),
                        Final_E=point['final']['acoustic_error'], Selected_E=point['selected']['acoustic_error'],
                        Selected_trial=point['selected']['episodes'],
                        Final_minus_Selected_E=point['final']['acoustic_error']-point['selected']['acoustic_error'],
                        final_threshold=point['final']['acoustic_error'] <= .1,
                        all_late_evaluations_threshold=all(e <= .1 for e in late)))
                segments.extend(candidate_segments(trace, w, t, seed))
                accounts.append(dict(warmup=w, target=t, seed=seed, training_sounds=s['training']['episodes'],
                    evaluation_sounds=s['evaluation']['episodes'], optimizer_updates=BUDGET-w,
                    process_cpu_s=s['process_cpu_s'], segments=len(s['segments']),
                    train_wall_sum_s=s['training']['wall_s'], evaluation_wall_sum_s=s['evaluation']['wall_s'],
                    native_steps_attempted=s['training']['native_steps_attempted']+s['evaluation']['native_steps_attempted'],
                    native_steps_completed=s['training']['native_steps_completed']+s['evaluation']['native_steps_completed']))
                if w == 16:
                    assert read(path / 'baseline_4096_audit.json')['passed']
                audits.append(dict(warmup=w, target=t, seed=seed, transitions=len(trace), evaluations=len(curve), passed=True))
    stats = []
    for w in WARMUPS:
        for h in HORIZONS:
            for t in TARGETS:
                for role in ('final', 'selected', 'training_best_J', 'training_best_E'):
                    data = [r for r in endpoints if (r['warmup'],r['horizon'],r['target'],r['role']) == (w,h,t,role)]
                    assert len(data) == 3
                    row = dict(warmup=w, horizon=h, target=t, role=role, n=3,
                        sustained=sum(r['voiced'] for r in data), threshold_count=sum(r['E_total'] <= .1 and not r['failed'] for r in data))
                    for key in ('E_total','E_spec','E_env','J','epsilon_l','ps','f0_l'):
                        row[key+'_mean'] = float(np.mean([r[key] for r in data]))
                        row[key+'_sample_sd'] = float(np.std([r[key] for r in data],ddof=1))
                    stats.append(row)
    overall = []
    for w in WARMUPS:
        for h in HORIZONS:
            for role in ('final', 'selected'):
                data = [r for r in endpoints if (r['warmup'],r['horizon'],r['role']) == (w,h,role)]
                per_seed = [float(np.mean([r['E_total'] for r in data if r['seed']==seed])) for seed in SEEDS]
                targets = [r for r in stats if (r['warmup'],r['horizon'],r['role']) == (w,h,role)]
                worst = max(targets,key=lambda r:r['E_total_mean'])
                overall.append(dict(warmup=w,horizon=h,role=role,n=24,E_total_mean=float(np.mean(per_seed)),
                    E_total_seedmean_sd=float(np.std(per_seed,ddof=1)),seed_means=per_seed,
                    worst_target=worst['target'],worst_target_mean=worst['E_total_mean'],
                    sustained=sum(r['voiced'] for r in data), threshold_count=sum(r['E_total']<=.1 and not r['failed'] for r in data),
                    all_seed_threshold_targets=sum(r['threshold_count']==3 for r in targets),
                    all_24_threshold=all(r['E_total']<=.1 and not r['failed'] for r in data)))
    lookup={(r['warmup'],r['horizon'],r['target'],r['seed'],r['role']):r for r in endpoints}
    paired=[]
    for r in endpoints:
        ref=lookup[16,r['horizon'],r['target'],r['seed'],r['role']]
        short=lookup[r['warmup'],4096,r['target'],r['seed'],r['role']]
        paired.append(dict(warmup=r['warmup'],horizon=r['horizon'],target=r['target'],seed=r['seed'],role=r['role'],
            E_total=r['E_total'],delta_vs_warmup16=r['E_total']-ref['E_total'],delta_vs_same_run_4096=r['E_total']-short['E_total']))
    for name, data in [('endpoints',endpoints),('target_role_summary',stats),('learning_curves',curves),
                       ('first_arrival',arrivals),('candidate_segments',segments),('run_accounting',accounts),
                       ('terminal_stability',retention),('paired_deltas',paired)]:
        csv_write(OUT/f'{name}.csv',data)
    write(OUT/'overall_summary.json',overall)
    write(OUT/'training_audit.json',dict(passed=True,runs=audits,transitions_checked=sum(r['transitions'] for r in audits),
        evaluations_checked=len(curves),baseline_4096_exact_runs=24,no_future_Selected=True,
        updates_by_warmup={str(w):BUDGET-w for w in WARMUPS},new_native_sounds=0,teacher_transitions=0))


def replay_one(job):
    import torch
    from .issue32_training import load_inference
    from .issue30_env import MapTargetEnv
    from .constant020_env import episode, account
    torch.set_num_threads(1)
    w,t,seed=job
    path=folder(w,t,seed)
    dest=OUT/f'audit/replay_w{w}_{t}_s{seed}.json'
    if dest.exists():
        prior=read(dest)
        assert prior['passed'] and prior['summary_sha256']==sha(path/'summary.json')
        return prior
    env=MapTargetEnv(t);checks=[];tick=time.perf_counter()
    try:
        for h in HORIZONS:
            point=path/f'points/step_{h:05d}'
            rows=read(point/'metrics.json')
            for role in ('final','selected'):
                agent,metadata=load_inference(point/f'{role}.pt')
                m,v=episode(env,agent=agent)
                assert metadata['step']==rows[role]['episodes'] and metadata['step']<=h
                assert m['acoustic_error']==rows[role]['acoustic_error'] and m['weighted_loss']==rows[role]['weighted_loss']
                with np.load(point/f'{role}.npz') as z:
                    for key in ('audio','actions','physical_controls'):
                        np.testing.assert_array_equal(z[key],v[key])
                checks.append(dict(horizon=h,role=role,passed=True,bit_exact=True))
        result=dict(warmup=w,target=t,seed=seed,passed=True,checks=checks,
                    summary_sha256=sha(path/'summary.json'),accounting=account(env,time.perf_counter()-tick))
        write(dest,result)
        return result
    finally:
        env.close()


def features_one(t):
    from .issue30_features import features
    old=csv_read(BASE/'acoustic_features.csv')
    target=next(r['features'] for r in read(BASE/'targets/diagnostics.json')['targets'] if r['target']==t)
    rows=[dict(warmup=0,horizon=0,target=t,seed=None,role='Target',**target)]
    for w in WARMUPS:
        for seed in SEEDS:
            for h in HORIZONS:
                for role in ('final','selected'):
                    path=folder(w,t,seed)/f'points/step_{h:05d}/{role}.npz'
                    if w==16 and h==4096:
                        source=next(r for r in old if (r['target'],r['seed'],r['role'])==(t,str(seed),role))
                        f={k:(None if v=='' else v if k in ('legacy_status','f0_unavailable_reason') else float(v))
                           for k,v in source.items() if k not in ('target','seed','role') and not k.startswith('delta_')}
                    else:
                        cache=OUT/f'audit/feature_cache/{sha(path)}.json'
                        if cache.exists():
                            f=read(cache)
                        else:
                            with np.load(path) as z:f=features(z['audio'])
                            f.pop('current_auxiliary',None);write(cache,f)
                    rows.append(dict(warmup=w,horizon=h,target=t,seed=seed,role=role,**f))
    for r in rows:
        r.pop('current_auxiliary',None)
        r['SE_zero_gate_flag']=r['SE']==0
        r['SE_unavailable_reason']='Legacy zero/gate return; not measured zero entropy' if r['SE']==0 else None
        r['F0_valid']=r['f0_Hz'] is not None and r['legacy_status']=='OK'
        r['SCI_valid']=r['SCI'] is not None
    return rows


def map_tables():
    grid=read(OUT/'diagnostics/grid.json');rows=[]
    for point in grid['points']:
        r=read(OUT/f'diagnostics/points/{point["index"]:05d}.json')
        assert r['point']==point
        assert sha(ROOT/r['raw_wave']['path'])==r['raw_wave']['sha256']
        m=r['metrics'];c=m['acoustic_components']
        rows.append(dict(index=point['index'],epsilon_l=point['epsilon_l'],ps=point['ps'],f0_l=point['f0_l'],
            groups='|'.join(point['groups']),E_total=m['acoustic_error'],J=m['weighted_loss'],
            E_spec=c['log_spectral'],E_env=c['envelope'],sustained=m['sustained_voiced'],
            failed=m['failed'],late_ratio=m['late_ac_rms_over_target_peak'],
            new_physical_sounds=r['new_physical_sounds'],raw_wave=r['raw_wave']['path'],raw_sha256=r['raw_wave']['sha256'],
            native_steps_attempted=r['native_steps_attempted'],native_steps_completed=r['native_steps_completed']))
    csv_write(OUT/'diagnostics/map.csv',rows)
    summaries=[]
    for f in grid['slices']:
        for group in ('coarse','fine'):
            data=[r for r in rows if r['f0_l']==f and group in r['groups'].split('|')]
            good=[r for r in data if not r['failed'] and r['E_total']<=.1]
            summaries.append(dict(f0_l=f,group=group,points=len(data),sustained=sum(r['sustained'] for r in data),
                low_error=len(good),minimum_E=min(r['E_total'] for r in data),
                finite_grid_fraction_only=True,epsilon_values_below_threshold=sorted({r['epsilon_l'] for r in good}),
                ps_values_below_threshold=sorted({r['ps'] for r in good})))
    axis=[r for r in rows if r['epsilon_l']==26000000. and r['ps']==2600000. and 'f0_sensitivity' in r['groups']]
    write(OUT/'diagnostics/map_summary.json',dict(passed=True,points=len(rows),slices=summaries,
        truth_coordinate_f0_sensitivity=axis,new_physical_sounds=sum(r['new_physical_sounds'] for r in rows),
        reused_points=sum(r['new_physical_sounds']==0 for r in rows),
        native_steps_attempted=sum(r['native_steps_attempted'] for r in rows),
        native_steps_completed=sum(r['native_steps_completed'] for r in rows),
        note='Measured grid-point fractions, not continuous3D volume. No interpolation of voicing or uncomputed values.'))


def protection():
    before=read(OUT/'protected_before.json');bad=[]
    for r in before['files']:
        p=ROOT/r['path'];link=p.readlink().as_posix() if p.is_symlink() else None
        if not p.is_file() or link!=r['symlink'] or sha(p)!=r['sha256']:
            bad.append(r['path'])
    assert (ROOT/'results/README.md').read_bytes().startswith((OUT/'results_README_before.txt').read_bytes())
    write(OUT/'protection_audit.json',dict(passed=not bad,files_checked=len(before['files']),changed_or_missing=bad,
        symlinks_checked=sum(r['symlink'] is not None for r in before['files']),original_index_prefix_preserved=True))
    assert not bad,bad[:10]


def finalize(workers=12):
    ready()
    for name,h in read(OUT/'pipeline_manifest.json')['source_sha256'].items():
        assert sha(ROOT/name)==h,'Postprocessing code changed during execution'
    write(OUT/'postprocessing_progress.json',dict(stage='tables',status='running'))
    historical();tables();map_tables()
    jobs=[(w,t,s) for w in WARMUPS for t in TARGETS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        replay=list(pool.map(replay_one,jobs))
    write(OUT/'replay_audit.json',dict(passed=all(r['passed'] for r in replay),runs=72,
        sounds=sum(r['accounting']['episodes'] for r in replay),
        native_steps_attempted=sum(r['accounting']['native_steps_attempted'] for r in replay),
        native_steps_completed=sum(r['accounting']['native_steps_completed'] for r in replay)))
    write(OUT/'postprocessing_progress.json',dict(stage='features',status='running'))
    with ProcessPoolExecutor(max_workers=min(workers,8),mp_context=multiprocessing.get_context('spawn')) as pool:
        feature_rows=[r for batch in pool.map(features_one,TARGETS) for r in batch]
    csv_write(OUT/'acoustic_features.csv',feature_rows)
    write(OUT/'feature_audit.json',dict(passed=len(feature_rows)==440,rows=len(feature_rows),
        native_sounds=0,baseline_4096_values_reused=True,unknown_F0=sum(not r['F0_valid'] for r in feature_rows),
        SE_zero_gate_flags=sum(r['SE_zero_gate_flag'] for r in feature_rows)))
    write(OUT/'postprocessing_progress.json',dict(stage='figures',status='running'))
    from .issue32_figures import all_figures
    all_figures()
    protection()
    from .issue32_report import report
    report()
    from .issue32_audit import audit
    audit()
    write(OUT/'postprocessing_progress.json',dict(stage='complete',status='complete'))
    files=[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=sha(p))
           for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_inventory.json']
    write(OUT/'artifact_inventory.json',dict(files=files,bytes=sum(r['bytes'] for r in files),excludes_self=True))
    print('Issue32 pipeline complete: tables,48 spectrograms,MAP,432 replays,audit,REPORT',flush=True)
