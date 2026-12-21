"""Saved-result tables, replay audit, and fixed-pool Critic inference."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from .issue35_data import *
from .issue35_capacity import compressed_csv,csv_read, audit as capacity_audit
from .issue33_data import score
from .issue30_analysis import csv_write, metric
from .issue32_analysis import candidate_segments


def point(condition,t,s):
    return folder(condition,t,s)/'points/step_04096'


def series(condition,t,s):
    p=folder(condition,t,s)
    return read(p/'training_trace.json.gz')[:4096],read(p/'curve.json.gz')[:33]


def score_row(row,t,c,role,s):
    r=dict(row)
    if 'actions' not in r:r['actions']=[r['action']]
    row=dict(condition=c,**metric(r,t,s,role),**{k:v for k,v in row_score(r,t,c).items() if k!='J'})
    for key,i in [('epsilon_l',0),('ps',2),('f0_l',3)]:
        truth=float(TARGETS[t][i])
        row[f'target_{key}']=truth
        row[f'{key}_relative_error_pct']=100*(row[key]-truth)/truth
    row['action_f0_distance_from_lower']=row['action_f0']+1
    row['target_action_f0']=float(inverse(TARGETS[t],c)[2])
    row['action_f0_minus_truth']=row['action_f0']-row['target_action_f0']
    row['f0_boundary']=bool(row['f0_l'] in (config(c)['f0_l_low'],config(c)['f0_l_high']))
    return row


def tables():
    ends=[]; curves=[]; segments=[]; retention=[]; stats=[]; overall=[]; paired=[]; candidate_rows=[]; force_distribution=[]
    for t in TARGETS:
        for s in SEEDS:
            baseline_trace,baseline_curve=series('E2',t,s)
            initial_policy=None
            for c in CONDITIONS:
                p=folder(c,t,s); summary=read(p/'summary.json')
                for name,h in summary['artifact_sha256'].items():assert sha(p/name)==h
                trace,curve=series(c,t,s)
                assert len(trace)==4096 and [r['episodes'] for r in curve]==list(range(0,4097,128))
                cfg=read(p/'config.json')
                if initial_policy is None:initial_policy=cfg['initial_policy_sha256']
                assert cfg['initial_policy_sha256']==initial_policy
                if c!='E2':
                    assert summary['status']=='complete' and summary['replay_checks']==4096
                    assert all(n==3840 for n in summary['optimizer_steps'].values())
                actions=np.array([r['action'] for r in trace])
                np.testing.assert_array_equal(actions[:WARMUP],np.array([r['action'] for r in baseline_trace[:WARMUP]]))
                controls=np.array([r['physical_controls'] for r in trace])
                np.testing.assert_allclose(controls[:,[0,2,3]],transform(actions,c),rtol=1e-14,atol=1e-8)
                np.testing.assert_array_equal(controls[:,1],35e6)
                np.testing.assert_array_equal(controls[:,4],49000.)
                if c!='E2':
                    updates=read(p/'schedule_updates.json.gz')
                    assert [r['trial'] for r in updates]==list(range(WARMUP+1,4097))
                    for r in updates:
                        assert {k:r[k] for k in schedule(c,r['trial'])}==schedule(c,r['trial'])
                    assert summary['new_training_candidates']==4096 and summary['new_evaluations']==33
                    assert cfg['initial_empty_replay'] and cfg['initial_empty_optimizers']
                for r in trace:
                    sc=row_score(r,t,c)
                    assert r['weighted_loss']==sc['J'] and r['reward']==float(np.float32(-sc['J']))
                    if not r['failed']:
                        comp=r['acoustic_components']
                        assert r['acoustic_error']==comp['log_spectral']+comp['envelope']
                    candidate_rows.append(dict(condition=c,target=t,seed=s,trial=r['episodes'],
                        E_total=r['acoustic_error'],E_spec=r['acoustic_components']['log_spectral'],
                        E_env=r['acoustic_components']['envelope'],**sc,reward=r['reward'],
                        voiced=r['sustained_voiced'],failed=r['failed'],initial_random=r['episodes']<=256,
                        epsilon_l=r['physical_controls'][0],ps=r['physical_controls'][2],f0_l=r['physical_controls'][3],alpha_before_update=r['alpha_before_update'],
                        **schedule(c,r['episodes'])))
                for r in curve:
                    assert r['learner_before']==r['learner_after']
                    assert r['gradient_updates']==max(0,r['episodes']-256)
                    ps=r['policy_statistics']
                    if c!='E2':
                        assert r['effective_schedule']==schedule(c,r['episodes'])
                    curves.append(dict(**score_row(r,t,c,'actor',s),alpha=ps['alpha'],
                        squashed_entropy_mc=ps['squashed_entropy_mc'],entropy_mc_se=ps['entropy_mc_se'],
                        **schedule(c,r['episodes']),schedule_values_source='fixed protocol' if r['episodes']<=WARMUP or (c=='E2' and r['episodes']<=2048) else 'optimizer observed',
                        **{f'{key}_{i}':v for key in ('latent_mean','latent_log_std','latent_std','normalized_action_std_mc') for i,v in enumerate(ps[key])},
                        **{f'action_sd_{i}':v for i,v in enumerate(ps['normalized_action_std_mc'])}))
                m=read(point(c,t,s)/'metrics.json')
                assert m['final']==curve[-1] and m['selected']==min(curve,key=lambda r:r['weighted_loss'])
                assert m['training_best_J']==min(trace,key=lambda r:r['weighted_loss'])
                assert m['training_best_E']==min(trace,key=lambda r:r['acoustic_error'])
                for role,r in dict(m,posthoc=min(curve,key=lambda r:r['acoustic_error'])).items():
                    ends.append(score_row(r,t,c,role,s))
                late=[r['acoustic_error'] for r in curve[-9:]]
                retention.append(dict(condition=c,target=t,seed=s,first_arrival=next((r['episodes'] for r in curve if r['acoustic_error']<=.1 and not r['failed']),None),
                    late_mean=float(np.mean(late)),late_sd=float(np.std(late,ddof=1)),late_threshold_count=sum(e<=.1 for e in late),
                    Final_minus_Selected_E=m['final']['acoustic_error']-m['selected']['acoustic_error']))
                segments.extend(dict(condition=c,**r) for r in candidate_segments(trace,256,t,s))
                for phase,group in [('warmup',trace[:256]),('shared_entropy',trace[256:2048]),('ramp',trace[2048:3072]),('hold',trace[3072:])]:
                    f=np.array([r['physical_controls'][3] for r in group])
                    force_distribution.append(dict(condition=c,target=t,seed=s,phase=phase,n=len(group),minimum=float(f.min()),
                        q25=float(np.quantile(f,.25)),median=float(np.median(f)),q75=float(np.quantile(f,.75)),maximum=float(f.max()),
                        below_truth=int(sum(f<49000)),near_truth=int(sum(abs(f-49000)<=4900)),
                        sustained=sum(r['sustained_voiced'] for r in group),threshold_count=sum(not r['failed'] and r['acoustic_error']<=.1 for r in group)))
    for c in CONDITIONS:
        for role in ('final','selected','posthoc','training_best_J','training_best_E'):
            rows=[r for r in ends if r['condition']==c and r['role']==role]
            for t in TARGETS:
                g=[r for r in rows if r['target']==t]
                stats.append(dict(condition=c,target=t,role=role,threshold_count=sum(r['E_total']<=.1 and not r['failed'] for r in g),
                    sustained=sum(r['voiced'] for r in g),**{k+'_mean':float(np.mean([r[k] for r in g])) for k in ('E_total','E_spec','E_env','J0','J_beta','J','epsilon_l','ps','f0_l')},
                    **{k+'_sd':float(np.std([r[k] for r in g],ddof=1)) for k in ('E_total','E_spec','E_env','J0','J_beta','J','epsilon_l','ps','f0_l')}))
            group=[r for r in stats if r['condition']==c and r['role']==role]
            seedmean=[np.mean([r['E_total'] for r in rows if r['seed']==s]) for s in SEEDS]
            worst=max(group,key=lambda r:r['E_total_mean'])
            overall.append(dict(condition=c,role=role,E_mean=float(np.mean(seedmean)),E_sd=float(np.std(seedmean,ddof=1)),
                threshold_count=sum(r['threshold_count'] for r in group),all_seed_targets=sum(r['threshold_count']==3 for r in group),
                sustained=sum(r['sustained'] for r in group),worst_target=worst['target'],worst_E=worst['E_total_mean']))
    lookup={(r['condition'],r['target'],r['seed'],r['role']):r for r in ends}
    for a,b in [('E2','E2-low')]:
        for t in TARGETS:
            for s in SEEDS:
                for role in ('final','selected'):
                    paired.append(dict(comparison=f'{b}-{a}',target=t,seed=s,role=role,
                        delta_E=lookup[b,t,s,role]['E_total']-lookup[a,t,s,role]['E_total']))
    for name,rows in [('endpoints',ends),('learning_curves',curves),('candidate_segments',segments),
                      ('retention',retention),('target_summary',stats),('paired_deltas',paired),('force_distribution',force_distribution)]:
        csv_write(OUT/f'{name}.csv',rows)
    compressed_csv(OUT/'candidate_scores.csv.gz',candidate_rows)
    write(OUT/'overall_summary.json',overall)
    write(OUT/'training_audit.json',dict(passed=True,runs=48,new_runs=24,reused_runs=24,actions_checked=len(candidate_rows),
        same_seed_random_action_prefix=True,independent_initialization=True,actual_schedule_updates_verified=True,updates_per_run=3840,
        no_future_selected=True,independent_evaluation_rng_unchanged=True))
    return ends


def replay(job):
    import torch
    from .issue35_training import load_inference,StudyEnv
    from .constant020_env import episode,account
    torch.set_num_threads(1)
    c,t,s=job
    dst=OUT/f'audit/replay_{c}_{t}_{s}.json'
    if dst.exists():
        r=read(dst);assert r['passed'] and r['summary_sha256']==sha(folder(c,t,s)/'summary.json');return r
    env=StudyEnv(t,c)
    try:
        for role in ('final','selected'):
            p=point(c,t,s);a,z=load_inference(p/f'{role}.pt')
            old=read(p/'metrics.json')[role]
            m,v=episode(env,agent=a)
            assert m['weighted_loss']==old['weighted_loss'] and m['acoustic_error']==old['acoustic_error']
            with np.load(p/f'{role}.npz') as data:
                for k in v:np.testing.assert_array_equal(v[k],data[k])
        r=dict(condition=c,target=t,seed=s,passed=True,summary_sha256=sha(folder(c,t,s)/'summary.json'),accounting=account(env,0.))
        write(dst,r);return r
    finally:env.close()


def features():
    from .issue30_features import features as measure
    from .issue30_data import wave_sha
    result=[];cache={}
    for source in (OLD,ISSUE33):
        for r in csv_read(source/'acoustic_features.csv'):
            cache[r['wave_sha256']]={k:v for k,v in r.items() if k not in ('condition','target','seed','role','wave_sha256')}
    for r in csv_read(ISSUE32/'acoustic_features.csv'):
        if r['role']=='Target':p=target_path(r['target'])
        else:p=ISSUE32/f"runs/warmup_{r['warmup']}/{r['target']}/seed_{r['seed']}/points/step_{int(r['horizon']):05d}/{r['role']}.npz"
        with np.load(p) as z:key=wave_sha(z['audio'])
        cache.setdefault(key,{k:v for k,v in r.items() if k not in ('warmup','horizon','target','seed','role')})
    new=0;reused=0
    for t in TARGETS:
        for c,s,role in [('Target',None,'Target')]+[(c,s,r) for c in CONDITIONS for s in SEEDS for r in ('final','selected')]:
            p=target_path(t) if c=='Target' else point(c,t,s)/f'{role}.npz'
            with np.load(p) as z:wave=z['audio'];key=wave_sha(wave)
            cp=OUT/f'audit/features/{key}.json'
            if key in cache:f=cache[key];reused+=1
            elif cp.exists():f=read(cp);reused+=1
            else:
                f=measure(wave);f.pop('current_auxiliary',None)
                f.update(SE_zero_gate_flag=f['SE']==0,SE_unavailable_reason='Legacy gate' if f['SE']==0 else None,
                    F0_valid=f['f0_Hz'] is not None,SCI_valid=f['SCI'] is not None)
                write(cp,f);new+=1
            cache[key]=f
            result.append(dict(condition=c,target=t,seed=s,role=role,wave_sha256=key,**f))
    csv_write(OUT/'acoustic_features.csv',result)
    write(OUT/'feature_audit.json',dict(rows=len(result),new_measurements=new,reused=reused,native_sounds=0))


def protection():
    old=read(OUT/'protected_before.json')
    for name,r in old.items():
        p=ROOT/name
        assert p.is_file() and sha(p)==r['sha256'] and (str(p.readlink()) if p.is_symlink() else None)==r['link'],name
    assert (ROOT/'results/README.md').read_bytes().startswith((OUT/'results_README_before.txt').read_bytes())
    write(OUT/'protection_audit.json',dict(passed=True,files=len(old)))





def transients():
    """Fixed display-STFT diagnostics; no changes to loss or waveform."""
    from .acoustic_views import display_psd,rms_envelope
    rows=[];summaries=[]
    for t in ('T6','T7','T8'):
        target,_=target_data(t);f,times,_,ref=display_psd(target)
        valid=(f>=250)&(f<=10000)
        band=(f>=4150)&(f<=4310)
        for c,s,role in [('Target',None,'Target')]+[(c,s,r) for c in CONDITIONS for s in SEEDS for r in ('final','selected')]:
            path=target_path(t) if c=='Target' else point(c,t,s)/f'{role}.npz'
            with np.load(path) as z:wave=z['audio']
            ff,tt,p,_=display_psd(wave);np.testing.assert_array_equal(f,ff);np.testing.assert_array_equal(times,tt)
            env=rms_envelope(wave,max(abs(target)))
            band_peak=10*np.log10(np.maximum(p[band].max(0)/ref,1e-12))
            peak=10*np.log10(np.maximum(p[valid].max(0)/ref,1e-12))
            dominant=f[valid][p[valid].argmax(0)]
            den=p[valid].sum(0)
            centroid=np.divide((p[valid]*f[valid,None]).sum(0),den,out=np.zeros_like(den),where=den>0)
            reached=np.flatnonzero(env>.05)
            onset=float(reached[0]/50000) if len(reached) else None
            for i,time in enumerate(times):
                rows.append(dict(target=t,condition=c,seed=s,role=role,time_s=float(time),
                    dominant_Hz=float(dominant[i]) if den[i]>0 else None,peak_db=float(peak[i]),
                    spectral_centroid_Hz=float(centroid[i]) if den[i]>0 else None,
                    rms_over_target_peak=float(env[round(time*50000)]),
                    T8_band_peak_db=float(band_peak[i]) if t=='T8' else None))
            summaries.append(dict(target=t,condition=c,seed=s,role=role,source=str(path.relative_to(ROOT)),sha256=sha(path),
                onset_proxy_s=onset,early_dominant_Hz=float(np.median(dominant[:3])) if np.all(den[:3]>0) else None,
                late_dominant_Hz=float(np.median(dominant[-9:])) if np.all(den[-9:]>0) else None,
                T8_band_frames_ge_minus30=int(sum(band_peak>=-30)) if t=='T8' else None,
                T8_band_sampled_fraction=float(np.mean(band_peak>=-30)) if t=='T8' else None,STFT_frames=len(times)))
    csv_write(OUT/'transient_frames.csv',rows);csv_write(OUT/'transient_summary.csv',summaries)
    write(OUT/'transient_definition.json',dict(window_ms=24.576,hop_ms=6.144,frequency_bin_Hz=40.690104166666664,
        onset_proxy='First centered 5 ms RMS / target peak > .05; sample times, window limits timing precision',
        dominant='Maximum PSD bin in 250..10000Hz; early median first3 frames, late median last9',
        T8_band_Hz=[4150,4310],T8_band_threshold_db=-30,
        T8_basis='Target exhibits ~936Hz harmonic spacing and a 4232Hz half-integer component. Fixed band proxy tracks target-matched component; frequency shifts and other harmonics can affect it.',
        caution='Frame fractions are not exact duration or a proof of period doubling. Window overlap; dominant peak can switch harmonics. No loss changes.',native_sounds=0))


def report():
    overall=read(OUT/'overall_summary.json');final=[r for r in overall if r['role']=='final']
    base=next(r for r in final if r['condition']=='E2');new=next(r for r in final if r['condition']=='E2-low')
    delta=new['E_mean']-base['E_mean']
    # Fixed decision: favor threshold count, then common mean if counts tie.
    adopt=(new['threshold_count'], -new['E_mean'])>(base['threshold_count'],-base['E_mean'])
    lines=['# MAP8音・E2の開閉外力下限拡張','',
        '[計画](PLAN.md) / [Issue本文](issue_snapshot.json) / [固定設定](manifest.json) / [再利用](reuse.json)',
        '', 'E2（下限49000）の24runを読取専用で参照し、E2-low（下限40000）の24runを4096候補ずつ独立初期化した。新規学習98304候補、792独立評価。真値49000の対数写像行動は-1から'+f'{inverse(TARGETS["T1"],"E2-low")[2]:.6f}へ移動した。',
        '共通E_total=E_spec+E_env、J=.75E_spec+.25E_env+.2P_voice。E2の目標entropyスケジュールを維持。',
        '全24runでFinal≤.10の条件：'+(', '.join(r['condition'] for r in final if r['threshold_count']==24) or 'なし（未達）')+'。',
        f"8音Final平均の新−既存差は{delta:+.6f}。共通条件の候補は"+('E2-low（達成数優先・同数の場合平均誤差で比較）' if adopt else '既存E2を維持（達成数優先・同数の場合平均誤差で比較）')+'。別seedでの確認を要する探索的比較。','',
        '|条件|役割|8音平均±seed平均標本SD|閾値達成/24|全seed達成Target/8|持続/24|最悪Target平均|','|---|---|---|---|---|---|---|']
    for r in overall:
        if r['role'] in ('final','selected'):
            lines.append(f"|{r['condition']}|{r['role']}|{r['E_mean']:.6f} ± {r['E_sd']:.6f}|{r['threshold_count']}|{r['all_seed_targets']}|{r['sustained']}|{r['worst_target']} {r['worst_E']:.6f}|")
    pairs=csv_read(OUT/'paired_deltas.csv')
    lines+=['',f'Finalの対応seed比較で改善したrunは{sum(float(r["delta_E"])<0 for r in pairs if r["role"]=="final")}/24。','',
        '|Target|条件|Final E_total±SD|Selected E_total平均|閾値内/3|f_e Final平均|','|---|---|---|---|---|---|']
    stats=csv_read(OUT/'target_summary.csv')
    for t in TARGETS:
        for c in CONDITIONS:
            a=next(r for r in stats if (r['target'],r['condition'],r['role'])==(t,c,'final'))
            b=next(r for r in stats if (r['target'],r['condition'],r['role'])==(t,c,'selected'))
            lines.append(f"|{t}|{c}|{float(a['E_total_mean']):.6f} ± {float(a['E_total_sd']):.6f}|{float(b['E_total_mean']):.6f}|{a['threshold_count']}|{float(a['f0_l_mean']):.2f}|")
    lines+=['','## 制御と保持','','|Target|条件|seed|Final E_total|ε相対誤差[%]|p相対誤差[%]|f_e相対誤差[%]|外力行動下限からの距離|','|---|---|---|---|---|---|---|---|']
    ends=csv_read(OUT/'endpoints.csv')
    for r in ends:
        if r['role']=='final':lines.append(f"|{r['target']}|{r['condition']}|{r['seed']}|{float(r['E_total']):.6f}|{float(r['epsilon_l_relative_error_pct']):+.3f}|{float(r['ps_relative_error_pct']):+.3f}|{float(r['f0_l_relative_error_pct']):+.3f}|{float(r['action_f0_distance_from_lower']):.6f}|")
    ret=csv_read(OUT/'retention.csv')
    lines+=['','|条件|終盤9点の閾値内平均|Final−Selected平均|','|---|---|---|']
    for c in CONDITIONS:
        g=[r for r in ret if r['condition']==c];lines.append(f"|{c}|{np.mean([float(r['late_threshold_count']) for r in g]):.2f}|{np.mean([float(r['Final_minus_Selected_E']) for r in g]):+.6f}|")
    lines+=['','真値・獲得制御・相対誤差・正規化行動・独立minEと候補bestは[endpoints.csv](endpoints.csv)。'
        '[初到達・保持](retention.csv)、[候補時期別外力分布](force_distribution.csv)、[対応seed差](paired_deltas.csv)。同じ音響誤差でも物理制御が一意であるとは限らない。',
        '', '## 過渡的な周波数構造','','既存E2と新条件は共通Target参照・表示STFT。24.576ms窓、6.144ms hop、40.69Hz周波数bin。'
        'T6発生時刻は5ms RMS/Target peak>.05の最初の時点、T7は初3/終9フレームのピーク周波数を補助指標にした。'
        'T8はTargetの約936Hz間隔の4232Hz半整数成分に基づく4150–4310Hz固定帯域の-30dB以上フレーム数。'
        '周波数ずれ・別倍音も影響するため、周期倍化の厳密な検出や正確な持続時間の推定ではない。'
        '報酬には追加していない。','',
        '|Target|条件|seed|5ms RMS到達[s]|初期dominant[Hz]|終盤dominant[Hz]|T8帯域proxy/29|','|---|---|---|---|---|---|---|']
    trans=csv_read(OUT/'transient_summary.csv')
    for r in trans:
        if r['role'] not in ('Target','final'):continue
        def fmt(k,n=4):return f'{float(r[k]):.{n}f}' if r[k]!='' else 'NA'
        lines.append(f"|{r['target']}|{r['condition']}|{r['seed'] or '—'}|{fmt('onset_proxy_s')}|{fmt('early_dominant_Hz',1)}|{fmt('late_dominant_Hz',1)}|{r['T8_band_frames_ge_minus30'] or '—'}|")
    lines+=['','[時間別値](transient_frames.csv) / [定義](transient_definition.json) / [全図](figures/README.md)。T6/T7/T8のスペクトログラムと併読する。',
        '', '初期分布変化と境界位置変更は同一写像変更の二つの効果。真値が全Targetで同じ合成音・3seedの結果から一般的な因果や最適性を断定しない。'
        'この比較を単一音の最終追加検証とし、上記共通条件をGCRL移行の候補とする。追加スイープは実施していない。',
        '', '[全候補のlossless gzip CSV](candidate_scores.csv.gz) / [圧縮監査](candidate_compression_audit.json) / [学習・方策統計](learning_curves.csv) / [音響特徴量](acoustic_features.csv)',
        '[実行会計](execution.json) / [事前検証](preflight/smoke_audit.json) / [境界検証](preflight/physical_boundary_audit.json) / [モデル再生](replay_audit.json) / [学習監査](training_audit.json) / [既存保護](protection_audit.json) / [容量監査](capacity_final.json) / [最終監査](final_audit.json)','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    (PURPOSE/'README.md').write_text(f'# Case A・MAP8音の外力探索下限\n\n[結果](experiments/{OUT.name}/REPORT.md)\n')


def finalize(workers=8):
    ready();tables()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        replays=list(pool.map(replay,[(c,t,s) for c in NEW for t in TARGETS for s in SEEDS]))
    write(OUT/'replay_audit.json',dict(passed=all(r['passed'] for r in replays),new_sounds=sum(r['accounting']['episodes'] for r in replays),E2_reused=48))
    features();transients()
    from .issue35_figures import all_figures
    all_figures();protection();report()
    from PIL import Image
    manifest=read(OUT/'figures/manifest.json')
    assert sum(r['kind']=='spectrogram' for r in manifest)==32
    for r in manifest:
        p=ROOT/r['path'];assert sha(p)==r['sha256'] and not r['text_clipping']
        with Image.open(p) as im:im.verify()
        if r['kind']=='spectrogram':
            assert r['axis_label_pt']==r['tick_pt']==46 and r['time_limits_s']==[.012288,.18432]
            assert r['db_limits']==[-70.,10.] and r['STFT_unchanged'] and r['time_shift_s']==0
            for u in r['input_files']:assert sha(ROOT/u['path'])==u['sha256']
            for seed,e in enumerate(r['seed_errors']):
                assert e==read(point(r['condition'],r['target'],seed)/'metrics.json')[r['role']]['acoustic_error']
    for name,h in ready()['source_sha256'].items():assert sha(OUT/'executed_sources'/name)==h
    e=read(OUT/'execution.json');assert e['training_candidates']==98304 and e['independent_evaluations']==792
    assert read(OUT/'feature_audit.json')['rows']==104
    assert read(OUT/'candidate_compression_audit.json')['rows']==196608
    capacity_audit('final')
    import re
    for doc in (OUT/'REPORT.md',OUT/'figures/README.md',PURPOSE/'README.md'):
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if '://' not in link and not link.startswith('#') and link!='final_audit.json':
                assert (doc.parent/link).exists(),(doc,link)
    write(OUT/'final_audit.json',dict(passed=True,new_runs=24,reused_runs=24,spectrograms=32,images=len(manifest),
        new_replays=read(OUT/'replay_audit.json')['new_sounds'],old_physical_recalculations=0,
        candidate_csv_gzip_lossless=True,capacity_passed=True,links_valid=True))
    index=ROOT/'results/README.md'
    entry='\n2026-12-21 Issue #35：[MAP8音・外力探索下限拡張](Phase1/CaseA/map_8targets_fe_lower_bound/README.md)。既存E2を参照し、新条件24runを独立学習・比較。\n'
    if entry not in index.read_text():
        with index.open('a') as stream:stream.write(entry)
