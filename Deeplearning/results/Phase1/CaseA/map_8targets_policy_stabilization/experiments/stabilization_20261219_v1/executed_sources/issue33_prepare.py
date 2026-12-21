"""Read-only reuse inventory, fixed diagnostic pool, reward and restart preflight."""
import gzip
import json
import shutil
from pathlib import Path
import numpy as np
from .issue33_data import *
from .issue32_analysis import csv_read
from .issue33_training import FactorEnv, run_segment
from .model import LIBRARY


def old_runs():
    for t in TARGETS:
        for s in SEEDS:
            yield 'issue30', t, s, BASE/f'runs/{t}/seed_{s}', (4096,)
            for depth in (3,4):
                yield f'issue31_depth{depth}', t,s, PREVIOUS/f'runs/depth_{depth}/{t}/seed_{s}', (4096,)
            for w in (16,256,1024):
                yield f'issue32_w{w}',t,s,OLD/f'runs/warmup_{w}/{t}/seed_{s}',(4096,8192,16384)


def pool_entry(row, path, label):
    c = row['acoustic_components']
    return dict(physical_controls=row['physical_controls'], E_spec=c['log_spectral'],
        E_env=c['envelope'], E_total=row['acoustic_error'], voiced=row['sustained_voiced'],
        failed=row['failed'], source=str(path.relative_to(ROOT)), selection=label,
        trial=row['episodes'], oracle=False)


def prepare():
    assert read(OLD/'final_audit.json')['passed']
    assert all(target_voice(t) for t in TARGETS), 'Target voice classification requires review'
    pools={t:[] for t in TARGETS}
    protected={}
    # Capture old files and link destinations, without modifying them.
    for p in (ROOT/'results').rglob('*'):
        if p.is_file() and OUT not in p.parents and PURPOSE not in p.parents and p != ROOT/'results/README.md':
            protected[str(p.relative_to(ROOT))]=dict(sha256=sha(p),link=str(p.readlink()) if p.is_symlink() else None)
    write(OUT/'protected_before.json', protected)
    (OUT/'results_README_before.txt').write_bytes((ROOT/'results/README.md').read_bytes())
    rescore=[]
    models=[]
    for label,t,s,path,horizons in old_runs():
        summary=read(path/'summary.json')
        assert summary['target_sha256']==sha(target_path(t))
        for name,h in summary['artifact_sha256'].items():
            assert sha(path/name)==h
        trace=read(path/'training_trace.json.gz')
        # Fixed strata: 3 quantiles in each voice class and each random/learned phase.
        warmup=int(label.split('_w')[-1]) if label.startswith('issue32') else 16
        for phase,items in [('random',trace[:warmup]),('learned',trace[warmup:])]:
            for v in (False,True):
                group=sorted((r for r in items if bool(r['sustained_voiced'])==v and not r['failed']),key=lambda r:r['acoustic_error'])
                if group:
                    for idx in sorted({0,len(group)//2,len(group)-1}):
                        pools[t].append(pool_entry(group[idx],path,f'{label}:{phase}:voice{v}:rank{idx}'))
        for h in horizons:
            point=path/f'points/step_{h:05d}' if label.startswith('issue32') else path
            metrics=read(point/'metrics.json') if label.startswith('issue32') else summary
            for role in ('final','selected'):
                pools[t].append(pool_entry(metrics[role],point, f'{label}:{h}:{role}'))
                models.append(dict(study=label,target=t,seed=s,horizon=h,role=role,
                                   path=str((point/f'{role}.pt').relative_to(ROOT)),
                                   sha256=sha(point/f'{role}.pt'), actor=pool_entry(metrics[role],point,role)))
            if label.startswith('issue32'):
                for role in ('training_best_J','training_best_E'):
                    pools[t].append(pool_entry(metrics[role],point,f'{label}:{h}:{role}'))
        if label.startswith('issue32'):
            for group,rows in [('random',trace[:warmup]),('learned',trace[warmup:]),('endpoints',[read(path/f'points/step_{h:05d}/metrics.json')[r] for h in horizons for r in ('final','selected')])]:
                for v in (False,True):
                    rs=[r for r in rows if r['sustained_voiced']==v]
                    if not rs:continue
                    j0=np.array([r['weighted_loss'] for r in rs]); jb=np.array([row_score(r,t,'C')['J_beta'] for r in rs])
                    assert all(row_score(r,t,'A')['J0']==r['weighted_loss'] for r in rs)
                    assert np.array_equal(j0,jb) if v else np.allclose(jb-j0,[0 if r['failed'] else BETA for r in rs])
                    rescore.append(dict(study=label,target=t,seed=s,group=group,voiced=v,n=len(rs),
                        J0_min=float(j0.min()),J0_mean=float(j0.mean()),J0_max=float(j0.max()),
                        Jbeta_min=float(jb.min()),Jbeta_mean=float(jb.mean()),Jbeta_max=float(jb.max())))
    grid=csv_read(OLD/'diagnostics/map.csv')
    map_rescore=[]
    for r in grid:
        c=[float(r['epsilon_l']),35e6,float(r['ps']),float(r['f0_l']),49000.]
        row=dict(physical_controls=c,E_spec=float(r['E_spec']),E_env=float(r['E_env']),E_total=float(r['E_total']),
                 voiced=r['sustained']=='True',failed=r['failed']=='True',source=str((OLD/'diagnostics/map.csv').relative_to(ROOT)),
                 selection='independent_MAP',trial=int(r['index']),oracle=c==TARGETS['T1'].tolist())
        pools['T1'].append(row)
        sc=score(row['E_spec'],row['E_env'],True,row['voiced'],row['failed'],'C')
        map_rescore.append(dict(**row,**sc))
    # Retain provenance of duplicate measured controls; unique candidates for ranks.
    for t, rows in pools.items():
        unique={}
        for r in rows:
            key=tuple(r['physical_controls'])
            if key in unique:
                old=unique[key]
                assert old['E_total']==r['E_total'] and old['voiced']==r['voiced']
                old['oracle']=old['oracle'] or r['oracle']
            else:unique[key]=r
        pools[t]=list(unique.values())
    from .issue30_analysis import csv_write
    csv_write(OUT/'beta_rescore_summary.csv',rescore)
    csv_write(OUT/'T1_MAP_rescore.csv',map_rescore)
    write(OUT/'historical_models.json',models)
    (OUT/'critic_pool.json.gz').write_bytes(gzip.compress(json.dumps(pools,allow_nan=False).encode(),mtime=0))
    print('Pool', {t:len(r) for t,r in pools.items()},'models',len(models),flush=True)
    # All exact-matching A results are already available; no B/C/D matching settings
    # in the retained MAP8 study manifests (all use linear, J0).
    reused=[]
    for t in TARGETS:
        for s in SEEDS:
            path=folder('A',t,s); cfg=read(path/'config.json')
            assert cfg['settings']==dict(CONFIG,episodes=16384,warmup_episodes=256)
            assert read(path/'points/step_04096/metrics.json')['final']['episodes']==4096
            assert read(path/'curve.json.gz')[32]['gradient_updates']==3840
            reused.append(dict(target=t,seed=s,path=str(path.relative_to(ROOT)),summary_sha256=sha(path/'summary.json')))
    write(OUT/'reuse.json',dict(A=reused,new_runs=72,old_map_points=len(grid),old_models=len(models),
        target_features_and_A_features='Issue32 acoustic_features.csv at horizon4096',
        overlap_check='MAP8 #30/#31/#32 manifests all linear action mapping and J0; no matching B/C/D run'))
    write(OUT/'beta_audit.json',dict(passed=True,beta=BETA,target_voicing={t:dict(voiced=target_voice(t),
        late_ratio=float(np.std(target_data(t)[0][-1000:])/max(abs(target_data(t)[0]).max(),1e-8))) for t in TARGETS},
        candidate_rows=sum(r['n'] for r in rescore if r['group']!='endpoints'),
        map_points=len(grid),failed_penalty_preserved=True,voiced_ranking_unchanged=True,
        T1_nonvoice_J0_min=min(r['J0'] for r in map_rescore if not r['voiced']),
        T1_nonvoice_Jbeta_min=min(r['J_beta'] for r in map_rescore if not r['voiced']),
        T1_voice_J0_min=min(r['J0'] for r in map_rescore if r['voiced']),native_sounds=0))
    m=dict(settings={c:config(c) for c in CONDITIONS},source_sha256=hashes(),
        native_library_sha256=sha(LIBRARY),plan_sha256=sha(OUT/'PLAN.md'),
        target_sha256={t:sha(target_path(t)) for t in TARGETS},pool_sha256=sha(OUT/'critic_pool.json.gz'))
    write(OUT/'preflight/protocol.json',m)
    for c in CONDITIONS:
        env=FactorEnv('T1',c)
        try:
            a=np.linspace(-1,1,1001);x=np.column_stack([a,a,a])
            p=transform(x,c)
            np.testing.assert_array_equal(p[0],LOW);np.testing.assert_array_equal(p[-1],HIGH)
            assert np.all(np.diff(p,axis=0)>0)
            ctrl=np.tile(TARGETS['T1'],(len(a),1));ctrl[:,[0,2,3]]=p
            np.testing.assert_allclose(inverse(ctrl,c),x,atol=1e-14)
            for v in (True,False):
                for g in (True,False):
                    assert score(.1,.2,v,g,False,c)['P_voice']==int(v!=g)
            assert score(0,0,True,False,True,c)['J']==1e6
        finally:env.close()
    # Real B/C/D transitions cross warmup; D interruption after updates.
    smoke=OUT/'preflight/smoke'
    for c in NEW:
        r=run_segment(c,'T1',0,272,smoke/'continuous',smoke=True,evaluation_every=128,horizon_points=())
        assert r['status']=='running' and r['optimizer_steps']['actor']==16
    paused=run_segment('D','T1',0,272,smoke/'interrupted',smoke=True,evaluation_every=128,horizon_points=(),pause_at=264)
    assert paused['status']=='paused'
    restored=run_segment('D','T1',0,272,smoke/'interrupted',smoke=True,evaluation_every=128,horizon_points=())
    assert restored['status']=='running'
    x=folder('D','T1',0,smoke/'continuous'); y=folder('D','T1',0,smoke/'interrupted')
    for name in ('training_trace.json.gz','curve.json.gz'):
        assert read(x/name)==read(y/name)
    import torch
    def state(p):
        return torch.load(p/read(p/'restart/latest.json')['file'],weights_only=False,map_location='cpu')
    assert state(x)['signature']==state(y)['signature']
    a=read(folder('A','T1',0)/'training_trace.json.gz')[:256]
    for c in NEW:
        b=read(folder(c,'T1',0,smoke/'continuous')/'training_trace.json.gz')[:256]
        assert [r['action'] for r in a]==[r['action'] for r in b]
    write(OUT/'preflight/smoke_audit.json',dict(passed=True,native_training=1088,native_eval=12,
        exact_sigterm_resume=True,warmup_actions_equal=True,updates_each=16))
    m['preflight_passed']=True
    for name in m['source_sha256']:
        dst=OUT/'executed_sources'/name;dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,dst)
    write(OUT/'manifest.json',m)
    print('Preflight passed',flush=True)


if __name__=='__main__':
    prepare()
