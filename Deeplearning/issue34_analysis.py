"""Saved-result tables, replay audit, and fixed-pool Critic inference."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from .issue34_data import *
from .issue33_data import score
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
            prefix_trace,prefix_curve=series('D',t,s)
            initial_policy=None
            for c in CONDITIONS:
                p=folder(c,t,s); summary=read(p/'summary.json')
                for name,h in summary['artifact_sha256'].items():assert sha(p/name)==h
                trace,curve=series(c,t,s)
                assert len(trace)==4096 and [r['episodes'] for r in curve]==list(range(0,4097,128))
                cfg=read(p/'config.json')
                if initial_policy is None:initial_policy=cfg['initial_policy_sha256']
                assert cfg['initial_policy_sha256']==initial_policy
                if c!='D':
                    assert summary['status']=='complete' and summary['replay_checks']==4096
                    assert all(n==3840 for n in summary['optimizer_steps'].values())
                actions=np.array([r['action'] for r in trace])
                assert trace[:PREFIX]==prefix_trace[:PREFIX]
                assert curve[:17]==prefix_curve[:17]
                controls=np.array([r['physical_controls'] for r in trace])
                np.testing.assert_allclose(controls[:,[0,2,3]],transform(actions,c),rtol=1e-14,atol=1e-8)
                np.testing.assert_array_equal(controls[:,1],35e6)
                np.testing.assert_array_equal(controls[:,4],49000.)
                if c!='D':
                    updates=read(p/'schedule_updates.json.gz')
                    assert [r['trial'] for r in updates]==list(range(PREFIX+1,4097))
                    for r in updates:
                        assert {k:r[k] for k in schedule(c,r['trial'])}==schedule(c,r['trial'])
                    assert summary['new_training_candidates']==2048 and summary['new_evaluations']==16
                    assert read(p/'prefix_audit.json')['passed']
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
                    if r['episodes']>PREFIX and c!='D':
                        assert r['effective_schedule']==schedule(c,r['episodes'])
                    curves.append(dict(**score_row(r,t,c,'actor',s),alpha=ps['alpha'],
                        squashed_entropy_mc=ps['squashed_entropy_mc'],entropy_mc_se=ps['entropy_mc_se'],
                        **schedule(c,r['episodes']),schedule_values_source='fixed protocol' if c=='D' or r['episodes']<=PREFIX else 'optimizer observed',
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
    for a,b in [('D',c) for c in NEW]:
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
    write(OUT/'training_audit.json',dict(passed=True,runs=120,new_runs=96,reused_runs=24,actions_checked=len(candidate_rows),
        exact_2048_trace_curve_prefix=True,actual_schedule_updates_verified=True,updates_per_run=3840,
        no_future_selected=True,independent_evaluation_rng_unchanged=True))
    return ends


def replay(job):
    import torch
    from .issue34_training import load_inference,FactorEnv
    from .constant020_env import episode,account
    torch.set_num_threads(1)
    c,t,s=job
    dst=OUT/f'audit/replay_{c}_{t}_{s}.json'
    if dst.exists():
        r=read(dst);assert r['passed'] and r['summary_sha256']==sha(folder(c,t,s)/'summary.json');return r
    env=FactorEnv(t,'D')
    try:
        reused=0
        for role in ('final','selected'):
            p=point(c,t,s);a,z=load_inference(p/f'{role}.pt')
            old=read(p/'metrics.json')[role]
            if role=='selected' and old['episodes']<=PREFIX:
                src=torch.load(prefix_path(t,s),map_location='cpu',weights_only=False)
                assert old==src['state']['best']['selected']
                for name,tensor in z['policy'].items():
                    assert torch.equal(tensor,src['state']['selected_model']['policy'][name])
                with np.load(p/f'{role}.npz') as data:
                    for k,v in src['state']['snapshots']['selected'].items():np.testing.assert_array_equal(v,data[k])
                reused+=1
                continue
            m,v=episode(env,agent=a)
            assert m['weighted_loss']==old['weighted_loss'] and m['acoustic_error']==old['acoustic_error']
            with np.load(p/f'{role}.npz') as data:
                for k in v:np.testing.assert_array_equal(v[k],data[k])
        r=dict(condition=c,target=t,seed=s,passed=True,reused_prefix_endpoints=reused,summary_sha256=sha(folder(c,t,s)/'summary.json'),accounting=account(env,0.))
        write(dst,r);return r
    finally:env.close()


def features():
    from .issue30_features import features as measure
    from .issue30_data import wave_sha
    result=[];cache={}
    for r in csv_read(OLD/'acoustic_features.csv'):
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


def critic_job(job):
    import torch
    from .issue30_training import load_checkpoint as load30
    from .issue31_training import load_checkpoint as load31
    from .issue32_training import load_inference as load32
    from .issue33_training import load_inference as load33
    from .issue34_training import load_inference as load34
    torch.set_num_threads(1)
    t=job['target'];model=ROOT/job['path'];c=job['condition']
    assert sha(model)==job['sha256']
    loaders={'issue30':load30,'issue31':load31,'issue32':load32,'issue33':load33,'issue34':load34}
    agent,_=loaders[job['study'].split('_')[0]](model)
    pool=read(OLD/'critic_pool.json.gz')[t]
    actor=job['actor']
    rows=pool+[dict(actor,selection='evaluated_Actor',oracle=False)]
    act=inverse([r['physical_controls'] for r in rows],c)
    obs=np.zeros((len(rows),8),np.float32);obs[:,0]=-1
    with torch.no_grad():
        q1,q2=agent.critic(torch.from_numpy(obs),torch.as_tensor(act,dtype=torch.float32))
    q1=q1.flatten().numpy();q2=q2.flatten().numpy();q=np.minimum(q1,q2)
    reward=np.array([-score(r['E_spec'],r['E_env'],target_voice(t),r['voiced'],r['failed'],'D')['J'] for r in rows])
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
    jobs=[]
    for c in NEW:
        for t in TARGETS:
            for s in SEEDS:
                p=point(c,t,s);m=read(p/'metrics.json')
                for role in ('final','selected'):
                    path=p/f'{role}.pt'
                    jobs.append(dict(study='issue34',condition=c,target=t,seed=s,horizon=4096,role=role,
                        path=str(path.relative_to(ROOT)),sha256=sha(path),actor=pool_entry(m[role],p,role)))
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        rows=[r for batch in pool.map(critic_job,jobs) for r in batch]
    rows.extend(r for r in csv_read(OLD/'critic_summary.csv') if r['study']=='issue33' and r['condition']=='D')
    csv_write(OUT/'critic_summary.csv',rows)
    write(OUT/'critic_audit.json',dict(passed=True,models=len(jobs),stratified_rows=len(rows),native_sounds=0,
        reused_D_models=48,frozen_pool_sha256=sha(OLD/'critic_pool.json.gz'),observation=[-1,0,0,0,0,0,0,0],
        target='one-step terminal reward; Replay dones=1,timeouts=0; no bootstrap',
        note='Retrospective finite pool from historical measured candidates; no causal claim. Actor row excluded from pool metrics.'))


def protection():
    old=read(OUT/'protected_before.json')
    for name,r in old.items():
        p=ROOT/name
        assert p.is_file() and sha(p)==r['sha256'] and (str(p.readlink()) if p.is_symlink() else None)==r['link'],name
    assert (ROOT/'results/README.md').read_bytes().startswith((OUT/'results_README_before.txt').read_bytes())
    write(OUT/'protection_audit.json',dict(passed=True,files=len(old)))



def finalize(workers=8):
    ready();tables()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        replays=list(pool.map(replay,[(c,t,s) for c in NEW for t in TARGETS for s in SEEDS]))
    write(OUT/'replay_audit.json',dict(passed=all(r['passed'] for r in replays),new_sounds=sum(r['accounting']['episodes'] for r in replays),D_reused=48,prefix_selected_reused=sum(r['reused_prefix_endpoints'] for r in replays)))
    features();critics(workers)
    from .issue34_figures import all_figures
    all_figures()
    protection();report()
    from PIL import Image
    manifest=read(OUT/'figures/manifest.json')
    assert sum(r['kind']=='spectrogram' for r in manifest)==80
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
    import re
    for doc in (OUT/'REPORT.md',OUT/'figures/README.md',PURPOSE/'README.md'):
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if '://' not in link and not link.startswith('#') and link!='final_audit.json':
                assert (doc.parent/link).exists(),(doc,link)
    e=read(OUT/'execution.json')
    assert e['training_candidates']==196608 and e['independent_evaluations']==1536
    assert read(OUT/'feature_audit.json')['rows']==248 and read(OUT/'critic_audit.json')['models']==192
    write(OUT/'final_audit.json',dict(passed=True,new_runs=96,reused_runs=24,spectrograms=80,
        images=len(manifest),new_replays=read(OUT/'replay_audit.json')['new_sounds'],old_physical_recalculations=0))
    index=ROOT/'results/README.md'
    entry='\n2026-12-19 Issue #34：[MAP8音・学習後半の方策安定化](Phase1/CaseA/map_8targets_policy_stabilization/README.md)。Dの完全な2048試行状態を利用し、4条件96runを継続学習・比較。\n'
    if entry not in index.read_text():
        with index.open('a') as stream:stream.write(entry)


def report():
    overall=read(OUT/'overall_summary.json')
    final=[r for r in overall if r['role']=='final']
    best=min(final,key=lambda r:r['E_mean'])
    base=next(r for r in final if r['condition']=='D')
    execution=read(OUT/'execution.json')
    lines=['# MAP8音・学習後半の探索抑制とActor LR低下','',
        '[計画](PLAN.md) / [Issue本文](issue_snapshot.json) / [設定](manifest.json) / [prefix照合](prefix_inventory.json)',
        '', f"既存D24runと96分岐runを比較した。各2048試行までの全学習状態・17評価をDから再利用し、"
        f"新規学習音{execution['training_candidates']:,}、独立評価音{execution['independent_evaluations']:,}。"
        '2049〜3072試行は線形補間、以後最終値を維持。E1/E2は目標entropy -4.5/-6、L1/L2はActor LR 1e-4/3e-5。',
        '共通E_total=E_spec+E_env、J=.75E_spec+.25E_env+.2P_voice。',
        '全24runでFinal≤.10の条件：'+(', '.join(r['condition'] for r in final if r['threshold_count']==24) or 'なし（未達）')+'。',
        f"8音Final平均最小は{best['condition']}（{best['E_mean']:.6f} ± {best['E_sd']:.6f}）、Dとの差{best['E_mean']-base['E_mean']:+.6f}。同一8音・3seedの探索的比較であり別seedでの確認が必要。",'',
        '|条件|役割|8音平均±seed平均標本SD|閾値達成/24|全seed達成Target/8|持続/24|最悪Target平均|',
        '|---|---|---|---|---|---|---|']
    for r in overall:
        if r['role'] in ('final','selected'):
            lines.append(f"|{r['condition']}|{r['role']}|{r['E_mean']:.6f} ± {r['E_sd']:.6f}|{r['threshold_count']}|{r['all_seed_targets']}|{r['sustained']}|{r['worst_target']} {r['worst_E']:.6f}|")
    lines+=['','## Dとの対応seed比較','','|条件|Final誤差差（平均）|改善run/24|終盤9点の閾値内平均|Final−Selected平均|','|---|---|---|---|---|']
    pair=csv_read(OUT/'paired_deltas.csv');ret=csv_read(OUT/'retention.csv')
    for c in CONDITIONS:
        x=[float(r['delta_E']) for r in pair if r['comparison']==f'{c}-D' and r['role']=='final']
        g=[r for r in ret if r['condition']==c]
        lines.append(f"|{c}|{np.mean(x) if x else 0:+.6f}|{sum(v<0 for v in x) if x else '—'}|{np.mean([float(r['late_threshold_count']) for r in g]):.2f}|{np.mean([float(r['Final_minus_Selected_E']) for r in g]):+.6f}|")
    lines+=['','## Target別結果','','|Target|条件|Final E_total±SD|Selected E_total平均|持続/3|閾値内/3|','|---|---|---|---|---|---|']
    stats=csv_read(OUT/'target_summary.csv')
    for t in TARGETS:
        for c in CONDITIONS:
            a=next(r for r in stats if (r['target'],r['condition'],r['role'])==(t,c,'final'))
            b=next(r for r in stats if (r['target'],r['condition'],r['role'])==(t,c,'selected'))
            lines.append(f"|{t}|{c}|{float(a['E_total_mean']):.6f} ± {float(a['E_total_sd']):.6f}|{float(b['E_total_mean']):.6f}|{a['sustained']}|{a['threshold_count']}|")
    lines+=['','## 重点runの到達・保持と報酬順位','','|Target/seed|条件|初到達試行|Final|Selected|独立min E|終盤閾値内/9|','|---|---|---|---|---|---|---|']
    ends=csv_read(OUT/'endpoints.csv')
    for t,s in [('T1',0),('T1',1),('T1',2),('T5',2),('T6',2)]:
        for c in CONDITIONS:
            g=next(r for r in ret if (r['target'],int(r['seed']),r['condition'])==(t,s,c))
            values=[float(next(r['E_total'] for r in ends if (r['target'],int(r['seed']),r['condition'],r['role'])==(t,s,c,role))) for role in ('final','selected','posthoc')]
            lines.append(f"|{t}/{s}|{c}|{g['first_arrival'] or 'NA'}|{values[0]:.6f}|{values[1]:.6f}|{values[2]:.6f}|{g['late_threshold_count']}|")
    lines+=['','T1の発見と保持を分け、T6 seed2ではmin Jとmin E_totalの差も確認する。T7序盤の周波数変化はスペクトログラムを参照。',
        '全seedの[終端値](endpoints.csv)、[到達・保持](retention.csv)、[候補区間集計](candidate_segments.csv)、[対応差](paired_deltas.csv)。',
        '', '## 温度・行動分散・Criticの実測','',
        '|条件|Final平均α|Final推定entropy|Final tanh後外力SD|Critic RMSE平均|順位相関平均|','|---|---|---|---|---|---|']
    curves=csv_read(OUT/'learning_curves.csv');diag=csv_read(OUT/'critic_summary.csv')
    for c in CONDITIONS:
        g=[r for r in curves if r['condition']==c and r['trial']=='4096']
        q=[r for r in diag if r['condition']==c and r['role']=='final' and r['stratum']=='no_oracle']
        vals=[np.mean([float(r[k]) for r in g]) for k in ('alpha','squashed_entropy_mc','action_sd_2')]
        vals+= [np.mean([float(r[k]) for r in q if r[k]!='']) for k in ('RMSE','Spearman')]
        lines.append('|'+c+'|'+'|'.join(f'{v:.6f}' for v in vals)+'|')
    lines+=['','目標entropyと実測α・tanh前の分布・tanh後のSDを区別する。推定entropyは固定4096正規乱数によるsquash補正付きMC。温度optimizer LRとCritic LRは固定。新規runの2049以降の実効LR/entropyを全更新で検査した。Dと共通prefixの未保存実効スケジュールは固定仕様から記載し、計測値と区別。',
        'Criticは#33の固定候補を使用。Dの診断を再利用し、有限プールのQ予測・実測報酬・Actor選択差を比較した。回顧診断から因果を確定しない。',
        '個別効果はDとの対応seed差と保持指標を併読。組合せは未実施、次の検討は改善条件の別seed確認・組合せ・GCRL移行の判断。',
        '', '[学習曲線・方策統計](learning_curves.csv) / [Critic](critic_summary.csv) / [図一覧](figures/README.md) / [音響特徴量](acoustic_features.csv)',
        '[実行会計](execution.json) / [再生監査](replay_audit.json) / [学習監査](training_audit.json) / [既存保護](protection_audit.json) / [最終監査](final_audit.json)','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    (PURPOSE/'README.md').write_text(f'# Case A・MAP8音の学習後半安定化\n\n[結果](experiments/{OUT.name}/REPORT.md)\n')
