"""Saved-result tables, replay audit, and fixed-pool Critic inference."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from .issue33_data import *
from .issue30_analysis import csv_write, metric
from .issue32_analysis import csv_read, candidate_segments


def point(condition,t,s):
    return folder(condition,t,s)/'points/step_04096'


def series(condition,t,s):
    p=folder(condition,t,s)
    return read(p/'training_trace.json.gz')[:4096],read(p/'curve.json.gz')[:33]


def score_row(row,t,c,role,s):
    r=dict(row)
    if 'actions' not in r:r['actions']=[r['action']]
    return dict(condition=c,**metric(r,t,s,role),**{k:v for k,v in row_score(r,t,c).items() if k!='J'})


def tables():
    ends=[]; curves=[]; segments=[]; retention=[]; stats=[]; overall=[]; paired=[]; candidate_rows=[]
    for t in TARGETS:
        for s in SEEDS:
            original_actions=None
            initial_policy=None
            random_rows={}
            for c in CONDITIONS:
                p=folder(c,t,s); summary=read(p/'summary.json')
                for name,h in summary['artifact_sha256'].items():assert sha(p/name)==h
                trace,curve=series(c,t,s)
                assert len(trace)==4096 and [r['episodes'] for r in curve]==list(range(0,4097,128))
                cfg=read(p/'config.json')
                if initial_policy is None:initial_policy=cfg['initial_policy_sha256']
                assert cfg['initial_policy_sha256']==initial_policy
                if c!='A':
                    assert summary['status']=='complete' and summary['replay_checks']==4096
                    assert all(n==3840 for n in summary['optimizer_steps'].values())
                actions=np.array([r['action'] for r in trace])
                if original_actions is None:original_actions=actions[:256].copy()
                np.testing.assert_array_equal(original_actions,actions[:256])
                controls=np.array([r['physical_controls'] for r in trace])
                expected=transform(actions,c)
                np.testing.assert_allclose(controls[:,[0,2,3]],expected,rtol=1e-14,atol=1e-8)
                np.testing.assert_array_equal(controls[:,1],35e6)
                np.testing.assert_array_equal(controls[:,4],49000.)
                random_rows[c]=trace[:256]
                if c in 'CD':
                    ref=random_rows['A' if c=='C' else 'B']
                    for a,b in zip(ref,trace[:256]):
                        for k in ('physical_controls','acoustic_error','sustained_voiced','acoustic_components'):
                            assert a[k]==b[k]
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
                        epsilon_l=r['physical_controls'][0],ps=r['physical_controls'][2],f0_l=r['physical_controls'][3]))
                for r in curve:
                    assert r['learner_before']==r['learner_after']
                    assert r['gradient_updates']==max(0,r['episodes']-256)
                    curves.append(dict(**score_row(r,t,c,'actor',s),alpha=r['policy_statistics']['alpha'],
                        **{f'action_sd_{i}':v for i,v in enumerate(r['policy_statistics']['normalized_action_std_mc'])}))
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
    for a,b in [('A','B'),('A','C'),('B','D'),('C','D')]:
        for t in TARGETS:
            for s in SEEDS:
                for role in ('final','selected'):
                    paired.append(dict(comparison=f'{b}-{a}',target=t,seed=s,role=role,
                        delta_E=lookup[b,t,s,role]['E_total']-lookup[a,t,s,role]['E_total']))
    for name,rows in [('endpoints',ends),('learning_curves',curves),('candidate_segments',segments),
                      ('retention',retention),('target_summary',stats),('paired_deltas',paired),
                      ('candidate_scores',candidate_rows)]:
        csv_write(OUT/f'{name}.csv',rows)
    write(OUT/'overall_summary.json',overall)
    write(OUT/'training_audit.json',dict(passed=True,runs=96,new_runs=72,reused_runs=24,actions_checked=len(candidate_rows),
        all_random_action_prefixes_equal=True,same_mapping_random_physics_equal=True,updates_per_run=3840,
        no_future_selected=True,independent_evaluation_rng_unchanged=True))
    return ends


def replay(job):
    import torch
    from .issue33_training import load_inference,FactorEnv
    from .constant020_env import episode,account
    torch.set_num_threads(1)
    c,t,s=job
    dst=OUT/f'audit/replay_{c}_{t}_{s}.json'
    if dst.exists():
        r=read(dst);assert r['passed'] and r['summary_sha256']==sha(folder(c,t,s)/'summary.json');return r
    env=FactorEnv(t,c)
    try:
        for role in ('final','selected'):
            p=point(c,t,s);a,z=load_inference(p/f'{role}.pt')
            m,v=episode(env,agent=a);old=read(p/'metrics.json')[role]
            assert m['weighted_loss']==old['weighted_loss'] and m['acoustic_error']==old['acoustic_error']
            with np.load(p/f'{role}.npz') as data:
                for k in v:np.testing.assert_array_equal(v[k],data[k])
        r=dict(condition=c,target=t,seed=s,passed=True,summary_sha256=sha(folder(c,t,s)/'summary.json'),accounting=account(env,0.))
        write(dst,r);return r
    finally:env.close()


def features():
    from .issue30_features import features as measure
    from .issue30_data import wave_sha
    old=csv_read(OLD/'acoustic_features.csv')
    result=[];cache={}
    # Reuse the actual waveform identity, including across Selected/Final and past studies.
    for r in old:
        if r['role']=='Target':p=target_path(r['target'])
        else:p=OLD/f"runs/warmup_{r['warmup']}/{r['target']}/seed_{r['seed']}/points/step_{int(r['horizon']):05d}/{r['role']}.npz"
        with np.load(p) as z:key=wave_sha(z['audio'])
        cache[key]={k:v for k,v in r.items() if k not in ('warmup','horizon','target','seed','role')}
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


def critic_job(job):
    import torch
    from .issue30_training import load_checkpoint as load30
    from .issue31_training import load_checkpoint as load31
    from .issue32_training import load_inference as load32
    from .issue33_training import load_inference as load33
    torch.set_num_threads(1)
    t=job['target'];model=ROOT/job['path'];c=job['condition']
    assert sha(model)==job['sha256']
    loaders={'issue30':load30,'issue31':load31,'issue32':load32,'issue33':load33}
    agent,_=loaders[job['study'].split('_')[0]](model)
    pool=read(OUT/'critic_pool.json.gz')[t]
    actor=job['actor']
    rows=pool+[dict(actor,selection='evaluated_Actor',oracle=False)]
    act=inverse([r['physical_controls'] for r in rows],c)
    obs=np.zeros((len(rows),8),np.float32);obs[:,0]=-1
    with torch.no_grad():
        q1,q2=agent.critic(torch.from_numpy(obs),torch.as_tensor(act,dtype=torch.float32))
    q1=q1.flatten().numpy();q2=q2.flatten().numpy();q=np.minimum(q1,q2)
    reward=np.array([-score(r['E_spec'],r['E_env'],target_voice(t),r['voiced'],r['failed'],c)['J'] for r in rows])
    e=np.array([r['E_total'] for r in rows]);v=np.array([r['voiced'] for r in rows]);oracle=np.array([r['oracle'] for r in rows])
    output=[]
    for label,mask in [('all',~np.array([r['failed'] for r in rows])),('no_oracle',~oracle),('voiced',v&~oracle),('nonvoiced',~v&~oracle),('low_error',(e<=.1)&~oracle)]:
        mask[-1]=False
        ix=np.flatnonzero(mask)
        if not len(ix):continue
        best=ix[np.argmax(q[ix])];true=ix[np.argmax(reward[ix])];low=ix[np.argmin(e[ix])]
        def corr(x,y):
            return float(spearmanr(x,y).statistic) if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0 else None
        output.append(dict(**{k:job[k] for k in ('study','condition','target','seed','horizon','role','path')},
            stratum=label,n=len(ix),RMSE=float(np.sqrt(np.mean((q[ix]-reward[ix])**2))),
            MAE=float(np.mean(abs(q[ix]-reward[ix]))),Q1_RMSE=float(np.sqrt(np.mean((q1[ix]-reward[ix])**2))),
            Q2_RMSE=float(np.sqrt(np.mean((q2[ix]-reward[ix])**2))),
            Spearman=corr(q[ix],reward[ix]),reward_vs_negative_E_Spearman=corr(reward[ix],-e[ix]),
            mean_bias=float(np.mean(q[ix]-reward[ix])),best_Q_E=float(e[best]),best_Q_reward=float(reward[best]),
            best_reward_E=float(e[true]),best_reward_Q=float(q[true]),best_E=float(e[low]),
            best_E_Q_rank=int(1+sum(q[ix]>q[low])),best_E_reward_rank=int(1+sum(reward[ix]>reward[low])),
            actor_E=float(e[-1]),actor_reward=float(reward[-1]),actor_Q=float(q[-1]),
            candidate_maxQ_minus_actorQ=float(q[best]-q[-1])))
    name=f"{job['study']}_{c}_{t}_{job['seed']}_{job['horizon']}_{job['role']}"
    detail=[dict(**r,Q1=float(q1[i]),Q2=float(q2[i]),minQ=float(q[i]),measured_reward=float(reward[i]),
        action=act[i].tolist()) for i,r in enumerate(rows)]
    write(OUT/f'critic_predictions/{name}.json',dict(model=job['path'],model_sha256=job['sha256'],rows=detail))
    return output


def critics(workers):
    from .issue33_prepare import pool_entry
    jobs=[dict(r,condition='A') for r in read(OUT/'historical_models.json')]
    for c in NEW:
        for t in TARGETS:
            for s in SEEDS:
                p=point(c,t,s);m=read(p/'metrics.json')
                for role in ('final','selected'):
                    path=p/f'{role}.pt'
                    jobs.append(dict(study='issue33',condition=c,target=t,seed=s,horizon=4096,role=role,
                        path=str(path.relative_to(ROOT)),sha256=sha(path),actor=pool_entry(m[role],p,role)))
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        rows=[r for batch in pool.map(critic_job,jobs) for r in batch]
    csv_write(OUT/'critic_summary.csv',rows)
    write(OUT/'critic_audit.json',dict(passed=True,models=len(jobs),stratified_rows=len(rows),native_sounds=0,
        frozen_pool_sha256=sha(OUT/'critic_pool.json.gz'),observation=[-1,0,0,0,0,0,0,0],
        target='one-step terminal reward; Replay dones=1,timeouts=0; no bootstrap',
        note='Retrospective finite pool from historical measured candidates; no causal claim. Actor row excluded from pool metrics.'))


def protection():
    old=read(OUT/'protected_before.json')
    for name,r in old.items():
        p=ROOT/name
        assert p.is_file() and sha(p)==r['sha256'] and (str(p.readlink()) if p.is_symlink() else None)==r['link'],name
    assert (ROOT/'results/README.md').read_bytes().startswith((OUT/'results_README_before.txt').read_bytes())
    write(OUT/'protection_audit.json',dict(passed=True,files=len(old)))


def report():
    overall=read(OUT/'overall_summary.json');final=[r for r in overall if r['role']=='final']
    best=min(final,key=lambda r:r['E_mean'])
    lines=['# MAP8音・開閉外力写像と発声不一致ペナルティ','',
        '[実験計画](PLAN.md) / [Issue本文](issue_snapshot.json) / [固定設定](manifest.json) / [再利用](reuse.json)',
        '', 'Aは#32のwarmup256・4096保存点24run。B/C/Dの72runを独立初期化し4096試行ずつ実行した。',
        '共通E_total=E_spec+E_env、J0=.75E_spec+.25E_env、Jβ=J0+.2P_voice。数値異常罰則は1e6。',
        '全24runでFinal≤.10の条件：'+(', '.join(r['condition'] for r in final if r['threshold_count']==24) or 'なし（未達）')+'。',
        f"8音平均最小の共通条件は{best['condition']}（{best['E_mean']:.6f} ± {best['E_sd']:.6f}）。3seedの探索的比較。",'',
        '|条件|役割|8音平均±seed平均標本SD|閾値達成/24|全seed達成Target/8|持続/24|最悪Target平均|',
        '|---|---|---|---|---|---|---|']
    for r in overall:
        if r['role'] in ('final','selected'):
            lines.append(f"|{r['condition']}|{r['role']}|{r['E_mean']:.6f} ± {r['E_sd']:.6f}|{r['threshold_count']}|{r['all_seed_targets']}|{r['sustained']}|{r['worst_target']} {r['worst_E']:.6f}|")
    lines+=['','## 対応seed差','', '|比較|Final差の平均|改善run/24|','|---|---|---|']
    pair=csv_read(OUT/'paired_deltas.csv')
    for label in ('B-A','C-A','D-B','D-C'):
        x=[float(r['delta_E']) for r in pair if r['comparison']==label and r['role']=='final']
        lines.append(f'|{label}|{np.mean(x):+.6f}|{sum(v<0 for v in x)}|')
    lines+=['','## 重点Target','', '|Target|条件|Final平均±SD|Selected平均|持続/3|閾値内/3|','|---|---|---|---|---|---|']
    stats=csv_read(OUT/'target_summary.csv')
    for t in TARGETS:
        for c in CONDITIONS:
            a=next(r for r in stats if (r['target'],r['condition'],r['role'])==(t,c,'final'))
            b=next(r for r in stats if (r['target'],r['condition'],r['role'])==(t,c,'selected'))
            lines.append(f"|{t}|{c}|{float(a['E_total_mean']):.6f} ± {float(a['E_total_sd']):.6f}|{float(b['E_total_mean']):.6f}|{a['sustained']}|{a['threshold_count']}|")
    lines+=['','T1の発見と定着、T2/T6の周波数構造、T3/T5/T8のSelected→Final差を区別する。',
        '候補・初到達と終盤9点は[candidate_segments.csv](candidate_segments.csv)、[retention.csv](retention.csv)。',
        '各runの全実測値は[endpoints.csv](endpoints.csv)、[learning_curves.csv](learning_curves.csv)、[candidate_scores.csv](candidate_scores.csv)。',
        '', '## Critic診断','',
        '事前固定の同一物理候補を各写像の逆変換で入力。Q1/Q2/minQと当該報酬を比較した。終端1stepなので教師は実測報酬。',
        'oracle除外、持続/非持続、低誤差の各層を区別した。候補は過去探索およびT1独立MAPから選んだ有限集合。最終方策の回顧診断であり学習途中の因果関係を確定しない。',
        '|条件|Final平均RMSE|平均Spearman|高Q候補優位の平均Q差|','|---|---|---|---|']
    cr=csv_read(OUT/'critic_summary.csv')
    for c in CONDITIONS:
        g=[r for r in cr if r['condition']==c and r['role']=='final' and r['stratum']=='no_oracle' and (r['study']=='issue33' or (r['study']=='issue32_w256' and r['horizon']=='4096'))]
        vals=[float(r['Spearman']) for r in g if r['Spearman']]
        lines.append(f"|{c}|{np.mean([float(r['RMSE']) for r in g]):.6f}|{np.mean(vals):.4f}|{np.mean([float(r['candidate_maxQ_minus_actorQ']) for r in g]):.6f}|")
    lines+=['','実測報酬順位とE_total順位、Critic順位、決定論的Actorと候補の差は[診断CSV](critic_summary.csv)に保存。entropyを含むSACの決定論的Actorが有限候補中の最大Qを選ばないこともある。',
        '未達時は報酬・探索entropy・後半LR/方策安定化の候補をこの層別診断から検討する。GCRLは別課題。',
        '', '[全図](figures/README.md) / [音響特徴量](acoustic_features.csv) / [β事前検証](beta_audit.json) / [MAP再スコア](T1_MAP_rescore.csv)',
        '[学習監査](training_audit.json) / [再生監査](replay_audit.json) / [Critic監査](critic_audit.json) / [既存保護](protection_audit.json) / [会計](execution.json) / [最終監査](final_audit.json)','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    (PURPOSE/'README.md').write_text(f'# Case A・MAP8音の行動写像と発声不一致\n\n[結果](experiments/{OUT.name}/REPORT.md)\n')


def finalize(workers=8):
    ready();tables()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        replays=list(pool.map(replay,[(c,t,s) for c in NEW for t in TARGETS for s in SEEDS]))
    write(OUT/'replay_audit.json',dict(passed=all(r['passed'] for r in replays),new_sounds=sum(r['accounting']['episodes'] for r in replays),A_reused=48))
    features();critics(workers)
    from .issue33_figures import all_figures
    all_figures()
    protection();report()
    from PIL import Image
    manifest=read(OUT/'figures/manifest.json')
    assert sum(r['kind']=='spectrogram' for r in manifest)==64
    for r in manifest:
        p=ROOT/r['path'];assert sha(p)==r['sha256']
        with Image.open(p) as im:im.verify()
    write(OUT/'final_audit.json',dict(passed=True,new_runs=72,reused_runs=24,spectrograms=64,
        images=len(manifest),new_replays=144,old_physical_recalculations=0))
    index=ROOT/'results/README.md'
    entry=f'\n2026-12-19 Issue #33：[MAP8音・行動写像と発声不一致比較](Phase1/CaseA/map_8targets_action_mapping_voicing/README.md)。72新規runと24既存run、保存データによるCritic診断・比較図・監査。\n'
    if entry not in index.read_text(): 
        with index.open('a') as stream:stream.write(entry)
