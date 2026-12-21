"""Saved-result tables, replay audit, and fixed-pool Critic inference."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from .issue36_data import *
from .issue36_capacity import compressed_csv,csv_read, audit as capacity_audit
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
    row['f0_boundary']=bool(row['f0_l'] in (49000.,800000.))
    return row


def tables():
    ends=[]; curves=[]; segments=[]; retention=[]; stats=[]; overall=[]; paired=[]; candidate_rows=[]; force_distribution=[];account_rows=[]
    for t in TARGETS:
        for s in SEEDS:
            for c in CONDITIONS:
                p=folder(c,t,s);summary=read(p/'summary.json')
                for name,h in summary['artifact_sha256'].items():assert sha(p/name)==h
                trace,curve=series(c,t,s)
                assert len(trace)==4096 and [r['episodes'] for r in curve]==list(range(0,4097,128))
                cfg=read(p/'config.json')
                if c in NEW:
                    from .issue36_training import expected_steps
                    assert summary['status']=='complete' and summary['replay_checks']==4096
                    assert summary['optimizer_steps']==expected_steps(c,4096)[0]
                    assert cfg['independent_initialization']
                actions=np.array([r['action'] for r in trace])
                controls=np.array([r['physical_controls'] for r in trace])
                np.testing.assert_allclose(controls[:,[0,2,3]],transform(actions,c),rtol=1e-14,atol=1e-8)
                np.testing.assert_array_equal(controls[:,1],35e6)
                np.testing.assert_array_equal(controls[:,4],49000.)
                account_rows.append(dict(condition=c,target=t,seed=s,logical_training_candidates=4096,
                    logical_evaluations=33,actual_new_candidates=4096 if c in NEW else 0,
                    actual_new_evaluations=33 if c in NEW else 0,
                    optimizer_steps=json.dumps(summary['optimizer_steps']),training_wall_s=summary['training']['wall_s'],
                    evaluation_wall_s=summary['evaluation']['wall_s'],process_cpu_s=summary['process_cpu_s'],
                    time_scope='E2 suffix after reused D prefix' if c=='E2' else 'full run'))
                for r in trace:
                    sc=row_score(r,t,c)
                    assert r['weighted_loss']==sc['J'] and r['reward']==float(np.float32(-sc['J']))
                    if not r['failed']:
                        comp=r['acoustic_components']
                        assert r['acoustic_error']==comp['log_spectral']+comp['envelope']
                    candidate_rows.append(dict(condition=c,target=t,seed=s,trial=r['episodes'],
                        E_total=r['acoustic_error'],E_spec=r['acoustic_components']['log_spectral'],
                        E_env=r['acoustic_components']['envelope'],**sc,reward=r['reward'],
                        voiced=r['sustained_voiced'],failed=r['failed'],initial_random=r['episodes']<=256 and c!='PPO',
                        epsilon_l=r['physical_controls'][0],ps=r['physical_controls'][2],f0_l=r['physical_controls'][3],alpha_before_update=r.get('alpha_before_update'),
                        action_epsilon=r['action'][0],action_ps=r['action'][1],action_f0=r['action'][2],
                        stored_action=json.dumps(r.get('stored_action',r['action']),separators=(',',':')),
                        buffer_kind=r.get('buffer_kind','Replay_normalized'),sampled_log_prob=r.get('sampled_log_prob'),
                        sampled_value=r.get('sampled_value'),action_was_clipped=r.get('action_was_clipped'),
                        f0_boundary=r['physical_controls'][3] in (49000.,800000.)))
                for r in curve:
                    assert r['learner_before']==r['learner_after']
                    if c in NEW:
                        from .issue36_training import expected_steps
                        steps,updates=expected_steps(c,r['episodes'])
                        assert r['optimizer_steps']==steps and r['gradient_updates']==updates and r['post_update_evaluation']
                    else:assert r['gradient_updates']==max(0,r['episodes']-256)
                    ps=r['policy_statistics']
                    curves.append(dict(**score_row(r,t,c,'actor',s),alpha=ps.get('alpha'),
                        squashed_entropy_mc=ps.get('squashed_entropy_mc'),gaussian_entropy=ps.get('gaussian_entropy'),
                        distribution=ps.get('distribution','SAC squashed Gaussian' if c in ('D','E2') else c),
                        gradient_updates=r['gradient_updates'],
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
                segments.extend(dict(condition=c,**r) for r in candidate_segments(trace,0 if c=='PPO' else 256,t,s))
                for phase,group in [('trials_1_256',trace[:256]),('trials_257_2048',trace[256:2048]),('trials_2049_3072',trace[2048:3072]),('trials_3073_4096',trace[3072:])]:
                    f=np.array([r['physical_controls'][3] for r in group])
                    force_distribution.append(dict(condition=c,target=t,seed=s,phase=phase,n=len(group),minimum=float(f.min()),
                        q25=float(np.quantile(f,.25)),median=float(np.median(f)),q75=float(np.quantile(f,.75)),maximum=float(f.max()),
                        below_truth=int(sum(f<49000)),near_truth=int(sum(abs(f-49000)<=4900)),
                        sustained=sum(r['sustained_voiced'] for r in group),threshold_count=sum(not r['failed'] and r['acoustic_error']<=.1 for r in group),
                        lower_boundary=int(sum(f==49000)),upper_boundary=int(sum(f==800000)),
                        raw_gaussian_clipped=sum(bool(r['action_was_clipped']) for r in group) if c=='PPO' else None))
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
    for a,b in [('D','TD3'),('D','PPO'),('E2','TD3'),('E2','PPO'),('D','E2')]:
        for t in TARGETS:
            for s in SEEDS:
                for role in ('final','selected'):
                    paired.append(dict(comparison=f'{b}-{a}',target=t,seed=s,role=role,
                        delta_E=lookup[b,t,s,role]['E_total']-lookup[a,t,s,role]['E_total']))
    for name,rows in [('endpoints',ends),('learning_curves',curves),('candidate_segments',segments),
                      ('retention',retention),('target_summary',stats),('paired_deltas',paired),('force_distribution',force_distribution),('run_accounting',account_rows)]:
        csv_write(OUT/f'{name}.csv',rows)
    compressed_csv(OUT/'candidate_scores.csv.gz',candidate_rows)
    write(OUT/'overall_summary.json',overall)
    write(OUT/'training_audit.json',dict(passed=True,runs=96,new_runs=48,reused_runs=48,actions_checked=len(candidate_rows),
        independent_initialization=True,post_update_evaluation_verified=True,optimizer_steps_verified=True,ppo_raw_action_logprob_terminal_return_verified=True,
        no_future_selected=True,independent_evaluation_rng_unchanged=True))
    return ends


def replay(job):
    import torch
    from .issue36_training import load_inference,FactorEnv
    from .constant020_env import episode,account
    torch.set_num_threads(1)
    c,t,s=job
    dst=OUT/f'audit/replay_{c}_{t}_{s}.json'
    if dst.exists():
        r=read(dst);assert r['passed'] and r['summary_sha256']==sha(folder(c,t,s)/'summary.json');return r
    env=FactorEnv(t,'D')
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







def report():
    overall=read(OUT/'overall_summary.json');final=[r for r in overall if r['role']=='final']
    best=max(final,key=lambda r:(r['threshold_count'],-r['E_mean']))
    labels=dict(D='SAC-D',E2='SAC-E2',TD3='TD3',PPO='PPO')
    lines=['# MAP8音・SAC/TD3/PPO比較（GCRL移行前）','',
        '[計画](PLAN.md) / [Issue本文](issue_snapshot.json) / [設定](manifest.json) / [再利用](reuse.json)',
        '', 'SAC-D/E2各24runは既存結果の読取専用参照。両者は2048試行まで共通prefixを持つ。'
        'TD3/PPO各24runを独立初期化し、各4096候補・33独立評価で実行した。新規196608学習音・1584独立評価音。',
        '各条件で同一Target、物理範囲、対数外力写像、J=.75E_spec+.25E_env+.2P_voice、共通E_total=E_spec+E_envを維持。',
        '全24runでFinal≤.10の条件：'+(', '.join(labels[r['condition']] for r in final if r['threshold_count']==24) or 'なし（未達）')+'。',
        '暫定GCRL候補は'+labels[best['condition']]+f"（Final閾値達成{best['threshold_count']}/24、平均E={best['E_mean']:.6f}）。"
        '事前固定した閾値達成数優先、同数の場合平均誤差で比較する。3seedの探索的比較であり、別seed確認が必要。','',
        '|条件|役割|8音平均±seed平均標本SD|閾値達成/24|全seed達成Target/8|持続/24|最悪Target平均|',
        '|---|---|---|---|---|---|---|']
    for r in overall:
        if r['role'] in ('final','selected'):
            lines.append(f"|{labels[r['condition']]}|{r['role']}|{r['E_mean']:.6f} ± {r['E_sd']:.6f}|{r['threshold_count']}|{r['all_seed_targets']}|{r['sustained']}|{r['worst_target']} {r['worst_E']:.6f}|")
    pairs=csv_read(OUT/'paired_deltas.csv');ret=csv_read(OUT/'retention.csv')
    lines+=['','## SAC基準との対応seed差','','|比較|Final誤差差平均|改善run/24|','|---|---|---|']
    for c in ('TD3-D','PPO-D','TD3-E2','PPO-E2','E2-D'):
        x=[float(r['delta_E']) for r in pairs if r['comparison']==c and r['role']=='final']
        lines.append(f'|{c}|{np.mean(x):+.6f}|{sum(v<0 for v in x)}|')
    lines+=['','|条件|終盤9評価点で閾値内の平均数|Final−Selected平均|','|---|---|---|']
    for c in CONDITIONS:
        g=[r for r in ret if r['condition']==c]
        lines.append(f"|{labels[c]}|{np.mean([float(r['late_threshold_count']) for r in g]):.2f}|{np.mean([float(r['Final_minus_Selected_E']) for r in g]):+.6f}|")
    lines+=['','## Target別結果','','|Target|条件|Final E_total±SD|Selected E_total平均|持続/3|閾値内/3|','|---|---|---|---|---|---|']
    stats=csv_read(OUT/'target_summary.csv')
    for t in TARGETS:
        for c in CONDITIONS:
            a=next(r for r in stats if (r['target'],r['condition'],r['role'])==(t,c,'final'))
            b=next(r for r in stats if (r['target'],r['condition'],r['role'])==(t,c,'selected'))
            lines.append(f"|{t}|{labels[c]}|{float(a['E_total_mean']):.6f} ± {float(a['E_total_sd']):.6f}|{float(b['E_total_mean']):.6f}|{a['sustained']}|{a['threshold_count']}|")
    ends=csv_read(OUT/'endpoints.csv');lines+=['','## 評価・境界と保持','',
        '|条件|Final外力下限到達/24|Final全軸の外力相対誤差平均[%]|Selected外力下限到達/24|','|---|---|---|---|']
    for c in CONDITIONS:
        a=[r for r in ends if r['condition']==c and r['role']=='final']
        b=[r for r in ends if r['condition']==c and r['role']=='selected']
        lines.append(f"|{labels[c]}|{sum(float(r['f0_l'])==49000 for r in a)}|{np.mean([float(r['f0_l_relative_error_pct']) for r in a]):+.3f}|{sum(float(r['f0_l'])==49000 for r in b)}|")
    lines+=['','SACのtanh、TD3のtanh Actorと外部Normalノイズ、PPOのGaussianとclipでは境界に到達する仕組みが異なる。'
        'TD3の決定論的評価にはノイズを加えない。PPOは生Gaussian行動をrolloutに保存し、環境ではclip後の行動を対数写像した。'
        '物理制御の真値との違いは音響的等価性の可能性も考慮する。',
        'T6/T8のサブハーモニクスとT7序盤過渡は各TargetのFinal/Selectedスペクトログラムを比較する。'
        '全時間平均誤差や支配ピークだけで時間構造の一致・サブハーモニクスの持続を断定しない。',
        '[全評価・真値との相対誤差・minE/minJ](endpoints.csv) / [学習曲線](learning_curves.csv) / [初到達と保持](retention.csv) / [候補分布・境界](force_distribution.csv) / [対応差](paired_deltas.csv)。',
        '', '## 実効学習条件と計算会計','',
        'ネット幅128×128、ReLUを共通化。PPOは#27のTanhをReLUへ変更し活性化を統一した。PPOのortho初期化・Adam eps1e-5等は従来仕様。'
        'TD3はwarmup256、NormalActionNoise σ=.1、policy_delay2、target noise.2/clip.5、3840 Critic・1920 Actor更新。'
        'PPOはwarmupなし、128収集×32 rollout、epoch10×4minibatch、1280 optimizer step、内部epoch counter320、gae.95、ent0、vf.5、clip.2、max_grad_norm.5。'
        '全更新でLR3e-4を確認。1step終端なのでTD3教師とPPO returnは報酬。更新回数と経験数を区別する。',
        '|条件|optimizer更新/各run|記録CPU平均[s]|記録時間範囲|','|---|---|---|---|']
    accounts=csv_read(OUT/'run_accounting.csv')
    for c in CONDITIONS:
        g=[r for r in accounts if r['condition']==c]
        lines.append(f"|{labels[c]}|{g[0]['optimizer_steps']}|{np.mean([float(r['process_cpu_s']) for r in g]):.1f}|{g[0]['time_scope']}|")
    lines+=['','E2の実測時間はDから分岐した後半分である。全手法の比較は同じ論理候補数・評価点を基準とし、全run計算時間を直接同一視しない。'
        'TD3のランダム期間にもstock SB3の外部ノイズ処理を維持した。PPOの生行動/logprob/returnをrollout保存時に監査し、全評価は対応更新後に実行した。',
        'SACはこれまで多数の調整を行い、TD3/PPOは今回固定した設定。普遍的な手法優劣や要因の単独因果を示す比較ではない。'
        'GCRLへの移行判断は共通予算でのFinal精度、到達・保持、計算時間と今後の課題を踏まえる。',
        '', '[全候補gzip](candidate_scores.csv.gz) / [圧縮監査](candidate_compression_audit.json) / [音響特徴量](acoustic_features.csv) / [図一覧](figures/README.md)',
        '[実行会計](execution.json) / [前検証](preflight/smoke_audit.json) / [再生監査](replay_audit.json) / [学習監査](training_audit.json) / [既存保護](protection_audit.json) / [容量監査](capacity_final.json) / [最終監査](final_audit.json)','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    (PURPOSE/'README.md').write_text(f'# Case A・MAP8音の手法比較\n\n[結果](experiments/{OUT.name}/REPORT.md)\n')


def finalize(workers=8):
    ready();tables()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        replays=list(pool.map(replay,[(c,t,s) for c in NEW for t in TARGETS for s in SEEDS]))
    write(OUT/'replay_audit.json',dict(passed=all(r['passed'] for r in replays),new_sounds=sum(r['accounting']['episodes'] for r in replays),SAC_reused=96))
    features()
    from .issue36_figures import all_figures
    all_figures();protection();report()
    from PIL import Image
    manifest=read(OUT/'figures/manifest.json')
    assert sum(r['kind']=='spectrogram' for r in manifest)==64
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
    e=read(OUT/'execution.json');assert e['training_candidates']==196608 and e['independent_evaluations']==1584
    assert read(OUT/'feature_audit.json')['rows']==200
    assert read(OUT/'candidate_compression_audit.json')['rows']==393216
    capacity_audit('final')
    import re
    for doc in (OUT/'REPORT.md',OUT/'figures/README.md',PURPOSE/'README.md'):
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if '://' not in link and not link.startswith('#') and link!='final_audit.json':
                assert (doc.parent/link).exists(),(doc,link)
    write(OUT/'final_audit.json',dict(passed=True,new_runs=48,reused_runs=48,spectrograms=64,images=len(manifest),
        new_replays=read(OUT/'replay_audit.json')['new_sounds'],old_physical_recalculations=0,
        candidate_csv_gzip_lossless=True,capacity_passed=True,links_valid=True))
    index=ROOT/'results/README.md'
    entry='\n2026-12-21 Issue #36：[MAP8音・SAC/TD3/PPO比較](Phase1/CaseA/map_8targets_algorithm_comparison/README.md)。既存SAC D/E2を参照し、TD3/PPO各24runを比較。\n'
    if entry not in index.read_text():
        with index.open('a') as stream:stream.write(entry)
