"""Saved-data comparison, inference replay, report and repository audits."""
from .issue38_training import *
from .issue38_prepare import inventory
from .issue33_data import row_score,transform,target_voice
from .issue30_analysis import csv_write,metric
from .issue36_capacity import git,objects,LIMIT
from .acoustic_views import display_psd
from concurrent.futures import ProcessPoolExecutor
from statistics import mean,stdev
import multiprocessing
import itertools


def point(c,t,s):
    p=folder(c,t,s)
    return p if c=='SAC0' else p/'points/step_04096'


def jobs(methods):
    return itertools.product(methods,TARGETS,SEEDS)


def replay(job):
    torch.set_num_threads(1)
    c,t,s=job
    p=point(c,t,s)
    dest=OUT/'replay'/f'{c}_{t}_{s}.json'
    if dest.exists():
        assert read(dest)['passed'] and read(dest)['summary']==sha(folder(c,t,s)/'summary.json')
        return
    env=FactorEnv(t,'A' if c=='A' else 'D')
    try:
        agent=make_agent(c,s,env)
        for role in ('final','selected'):
            data=torch.load(p/f'{role}.pt',map_location='cpu',weights_only=True)
            assert data['condition']==c and data['source_sha256']==hashes()
            agent.policy.load_state_dict(data['policy'])
            row=read(p/'metrics.json')[role]
            assert row['episodes']==data['step']
            info,values=episode(env,agent=agent)
            for k in ('weighted_loss','acoustic_error','sustained_voiced','acoustic_components'):
                assert info[k]==row[k]
            with np.load(p/f'{role}.npz') as z:
                for name,value in values.items():np.testing.assert_array_equal(z[name],value)
        write(dest,dict(passed=True,summary=sha(folder(c,t,s)/'summary.json'),counts=account(env,0.)))
    finally:env.close()


def capacity(stage):
    paths={p for p in OUT.rglob('*') if p.is_file()}
    paths.update(ROOT.parent/n for n in git('ls-files','-m','-o','--exclude-standard','-z').decode().split('\0')
                 if n and (ROOT.parent/n).is_file())
    pending=objects(git('rev-list','--objects','@{u}..HEAD'))
    staged=[]
    for name in git('diff','--cached','--name-only','--diff-filter=ACMR','-z').decode().split('\0'):
        if name:staged+=objects(git('rev-parse',':'+name).strip()+b' '+name.encode()+b'\n')
    files=[dict(path=str(p.relative_to(ROOT.parent)),bytes=p.stat().st_size) for p in paths]
    large=[r for r in files+pending+staged if r['bytes']>=LIMIT]
    write(OUT/f'capacity_{stage}.json',dict(oversized=large,passed=not large,
          largest=max(files,key=lambda r:r['bytes']),checked=len(files),unpushed=len(pending),staged=len(staged)))
    assert not large,large


def measure(c,t,s,row,role):
    base=metric(row,t,s,role)
    values=row_score(row,t,'A' if c in ('A','SAC0') else 'D')
    assert values['J']==row['weighted_loss']
    result=dict(condition=c,**base,P_voice=values['P_voice'],target_voiced=target_voice(t))
    for key,i in [('epsilon_l',0),('ps',2),('f0_l',3)]:
        truth=float(TARGETS[t][i])
        result['truth_'+key]=truth
        result['abs_relative_'+key]=abs(result['delta_'+key])/truth
    return result


def temporal(x,ref):
    f,time,p=display_psd(x)[:3]
    main=f[p.argmax(0)]
    band=(f>=.45*ref)&(f<=.55*ref)
    active=(p[band].max(0)>p.max()*.01) if ref and band.any() else np.zeros_like(time,dtype=bool)
    step=float(np.diff(time).mean()*1000)
    return dict(early_Hz=float(np.median(main[time<.03])),next_Hz=float(np.median(main[(time>=.03)&(time<.06)])),
        half_ms=step*int(active.sum()),half_start_ms=float(time[active][0]*1000) if active.any() else '',
        half_end_ms=float(time[active][-1]*1000) if active.any() else '',
        tail_ratio=float(np.std(x[-1000:])))


def tables():
    curves=[];ends=[];selected=[];times=[];noise=[]
    for t in ('T6','T7','T8'):
        x=target_data(t)[0]
        f,tt,p=display_psd(x)[:3]
        ref=float(np.median(f[p[:,tt>.12].argmax(0)]))
        for c,s in [('Target',None),*itertools.product(METHODS,SEEDS)]:
            audio=x if c=='Target' else np.load(point(c,t,s)/'final.npz')['audio']
            times.append(dict(condition=c,target=t,seed=s,reference_Hz=ref,**temporal(audio,ref),
                              sustained=int(np.std(audio[-1000:])/np.max(abs(x))>.05)))
    for c,t,s in jobs(METHODS):
        d=folder(c,t,s)
        curve=read(d/'curve.json.gz')
        assert [r['episodes'] for r in curve]==list(range(0,4097,128))
        series=[measure(c,t,s,r,'actor') for r in curve]
        curves.extend(series)
        best=min(curve,key=lambda r:r['weighted_loss'])
        assert best['episodes']==read(d/'summary.json')['selected']['episodes']
        selected.append(dict(measure(c,t,s,best,'selected'),final_minus_selected=series[-1]['E_total']-best['acoustic_error']))
        ends.append(dict(series[-1],first_hit=next((r['trial'] for r in series if r['E_total']<=.1),''),
                         last9_hits=sum(r['E_total']<=.1 for r in series[-9:]),success=int(series[-1]['E_total']<=.1)))
        if c in END:
            trace=read(d/'training_trace.json.gz')
            assert len(trace)==4096
            for n,r in enumerate(trace,1):
                assert r['episodes']==n and r['initial_random']==(n<=config(c)['warmup_episodes'])
                if c!='B':assert r['sigma']==sigma(c,n)
                np.testing.assert_array_equal(transform(r['action'],'A' if c=='A' else 'D'),np.array(r['physical_controls'])[[0,2,3]])
            if c in ('C','D'):assert all(read(d/'prefix.json').values())
            noise.append(dict(condition=c,target=t,seed=s,**{f'n{i}':sigma(c,i) for i in [1,2048,2049,3071,3072,3073,4096]}))
    stats=[]
    for c in METHODS:
        for t in [*TARGETS,'all']:
            group=[r for r in ends if r['condition']==c and t in ('all',r['target'])]
            stat=dict(condition=c,target=t,hits=sum(r['success'] for r in group),
                      voiced=sum(r['voiced'] for r in group),failed=sum(r['failed'] for r in group))
            for key in ['E_total','E_spec','E_env','J','epsilon_l','ps','f0_l','abs_relative_epsilon_l','abs_relative_ps','abs_relative_f0_l']:
                v=[r[key] for r in group]
                stat[key]=mean(v)
                stat[key+'_sd']=stdev(v)
            stats.append(stat)
    for name,data in [('curves',curves),('final',ends),('selected',selected),('temporal',times),('summary',stats),('noise',noise)]:
        csv_write(OUT/f'{name}.csv',data)
    return curves,ends,stats,times


def report(ends,stats,times):
    import csv
    from .issue38_figures import LABELS
    lookup={(r['condition'],r['target'],r['seed']):r for r in ends}
    metrics={(r['condition'],r['target']):r for r in stats}
    ranking=sorted(METHODS,key=lambda c:(-metrics[c,'all']['hits'],metrics[c,'all']['E_total']))
    keys=('epsilon_l','ps','f0_l')
    def slide(r):
        return '/'.join(f'{r[k]/u:.5f}' for k,u in zip(keys,(1e7,1e6,1e4)))
    def truth(t):
        return dict(zip(keys,np.array(TARGETS[t])[[0,2,3]]))
    def cell(r):
        return f"{slide(r)} · {r['E_spec']:.6f} · {r['E_total']:.6f}"+(' 無声' if not r['voiced'] else '')+(' 失敗' if r['failed'] else '')
    def row(*items):return '|'+'|'.join(map(str,items))+'|'
    def table(*items):return [row(*items),row(*(['---']*len(items)))]
    lines=['# Issue 38 単音SACとTD3の比較','',
           '[図一覧](figures/README.md) · [Final](final.csv) · [横並び](wide.csv) · [統計](summary.csv) · [Selected](selected.csv) · [時間診断](temporal.csv) · [計画](PLAN.md) · [監査](audit.json)','',
           'Final は4096試行後の決定論的方策。SAC (initial) は#30、SACは#34 E2、TD3 Bは#36。各条件は同じ8音×3 seed。','',
           '## Final の成績','',*table('条件','≤0.10 /24','3 seed達成音数','平均E_total','最悪音と平均','持続 /24','失敗','平均絶対相対誤差 ε / p / f (%)')]
    for c in ranking:
        v=metrics[c,'all']
        worst=max(TARGETS,key=lambda t:metrics[c,t]['E_total'])
        lines.append(row(LABELS[c],v['hits'],sum(metrics[c,t]['hits']==3 for t in TARGETS),
                         f"{v['E_total']:.6f}",f"{worst} {metrics[c,worst]['E_total']:.6f}",v['voiced'],v['failed'],
                         ' / '.join(f"{v['abs_relative_'+k]*100:.2f}" for k in keys)))
    lines+=['','## Target別 E_total 平均 ± 標本SD','',*table('音',*LABELS.values())]
    for t in TARGETS:
        lines.append(row(t,*[f"{metrics[c,t]['E_total']:.6f} ± {metrics[c,t]['E_total_sd']:.6f}" for c in METHODS]))
    lines+=['','## 制御値とスペクトル誤差','',
            '各欄は εₗ / pₛ / fₑ（単位 10⁷ / 10⁶ / 10⁴）・E_spec・E_total。fₑは開閉外力。絶対相対誤差は絶対偏差÷真値。','']
    wide=[]
    for t in TARGETS:
        lines+=['### '+t,'',*table('seed','真値',*LABELS.values())]
        for s in SEEDS:
            rec=dict(target=t,seed=s,**{'truth_'+k:v for k,v in truth(t).items()})
            group=[lookup[c,t,s] for c in METHODS]
            for r in group:
                rec.update({r['condition']+'_'+k:r[k] for k in (*keys,'E_spec','E_env','E_total','J','voiced','failed')})
            wide.append(rec)
            lines.append(row(s,slide(truth(t)),*map(cell,group)))
        lines.append('')
    csv_write(OUT/'wide.csv',wide)
    lines+=['## 改善と保持','',
            'E_total のFinal平均差（後−前）。負が改善。最終9点は3072〜4096。初回到達は128刻みの独立評価時点。','',
            *table('音','SAC−当初','B−A','C−B','D−B','未達seed（TD3）')]
    for t in TARGETS:
        missed=[c+str(s) for c in END for s in SEEDS if not lookup[c,t,s]['success']]
        lines.append(row(t,*[f"{metrics[x,t]['E_total']-metrics[y,t]['E_total']:+.6f}"
                              for x,y in [('SAC','SAC0'),('B','A'),('C','B'),('D','B')]],' '.join(missed) or 'なし'))
    lines+=['','Selectedは各runの評価J最小（同点は最初）。Jは条件依存。途中の良い結果への差し替えは行わない。','',
            *table('条件','初回到達あり','終盤9点全達成','到達後Final逸脱','平均Final−Selected (E_total)')]
    with (OUT/'selected.csv').open() as f:sel=list(csv.DictReader(f))
    for c in METHODS:
        group=[r for r in ends if r['condition']==c]
        lines.append(row(LABELS[c],sum(r['first_hit']!='' for r in group),sum(r['last9_hits']==9 for r in group),
                         sum(r['first_hit']!='' and not r['success'] for r in group),
                         f"{mean(float(r['final_minus_selected']) for r in sel if r['condition']==c):+.6f}"))
    lines+=['','## 時間構造','',
            'T6の開閉外力の真値は49000。T6/T8は目標後半の優勢周波数の0.45〜0.55倍で各音の最大PSD比−20 dB超の累積フレーム時間。T7は開始30 msと続く30 msの優勢周波数中央値。表示用STFTの近似でサブハーモニクスの確証ではない。開始・終了はtemporal.csv参照。','',
            *table('条件','T6 外力 seed 0/1/2','T6 半周波数 ms','T8 半周波数 ms','T8 持続','T7 序盤 Hz → Hz')]
    for c in ['Target',*METHODS]:
        subset=lambda t:[r for r in times if r['condition']==c and r['target']==t]
        fmt=lambda t:' / '.join(f"{r['half_ms']:.1f}" for r in subset(t))
        fe='49000' if c=='Target' else ' / '.join(f"{lookup[c,'T6',s]['f0_l']:.2f}" for s in SEEDS)
        lines.append(row(LABELS.get(c,c),fe,fmt('T6'),fmt('T8'),sum(r['sustained'] for r in subset('T8')),
                         ' / '.join(f"{r['early_Hz']:.0f}→{r['next_Hz']:.0f}" for r in subset('T7'))))
    lines+=['','## 制御値の一致と失敗の内訳','',
            'T1・T2・T3・T5・T8について、各seedのFinalを対にして集計。差は同じTarget・seedの後条件から前条件を引いた値。','',
            *table('対象','平均ΔE_spec','平均ΔE_total','E改善 /15','3制御すべての絶対偏差も縮小 /15','改善しても1制御以上悪化 /15')]
    for start,end in [('SAC0','SAC'),('A','B'),('B','C'),('B','D')]:
        pairs=[(lookup[start,t,s],lookup[end,t,s]) for t in ('T1','T2','T3','T5','T8') for s in SEEDS]
        better=[(a,b) for a,b in pairs if a['E_total']>b['E_total']]
        lines.append(row(LABELS[start]+'→'+LABELS[end],*[f"{mean(b[k]-a[k] for a,b in pairs):+.6f}" for k in ('E_spec','E_total')],
            len(better),sum(all(b['abs_relative_'+k]<a['abs_relative_'+k] for k in keys) for a,b in better),
            sum(any(b['abs_relative_'+k]>a['abs_relative_'+k] for k in keys) for a,b in better)))
    lines+=['','## 探索条件と読み方','',
            'εₗ・pₛは線形。TD3 Aは初期16、外力線形、β=0。B/C/Dは初期256、外力対数、β=0.2。C/Dは試行2049から3072にかけてσを0.1から0.03/0.01に低下。教師方策のノイズは全TD3で0.2、clip=0.5。外部ノイズは決定論評価に使用しない。','',
            'E_total = E_spec + E_env。J は通常 0.75 E_spec + 0.25 E_env + β P_voice。持続判定は末尾20 msの標準偏差 / 目標peak > 0.05。E_specとE_envの平均・標本SD、制御値は [条件別集計](summary.csv) を参照。','']
    winner=ranking[0]
    td=next(c for c in ranking if c in END)
    lines+=['','## 次の候補','',
            f"事前順位では{LABELS[winner]}が第一候補。TD3内の候補は{LABELS[td]}。T6では同条件の平均誤差は{metrics[td,'T6']['E_total']:.6f}、SACは{metrics['SAC','T6']['E_total']:.6f}。"]
    for c in dict.fromkeys([winner,td]):
        lines.append(f"\n{LABELS[c]}で3 seedが揃わなかった音は"+'、'.join(t for t in TARGETS if metrics[c,t]['hits']<3)+'。')
    lines+=['','閾値は探索的な目安。低い音響誤差から制御値の一意性は導けない。各3 seedの単音比較であり、共有方策での順位は未検証。A→Bは複数変更の組合せ、B→C/Dは外部行動探索のみ。終端のため教師値は報酬で、target smoothingの一般的効果を評価していない。','',
            '## 会計','',
            '既存72 runを参照。Bに2048の完全状態がなく、新規72 runは独立開始。C/D各24 runでBと2048まで照合。294912候補・2376独立評価、別途144音の保存モデル再生。AはCritic/Actor 4080/2040、B/C/Dは3840/1920。事前試験は[別記録](preflight/checks.json)。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')


def finalize(workers):
    import shutil
    from . import issue38_figures as figs
    ready()
    for src in (Path(__file__),Path(figs.__file__)):
        dst=OUT/'executed_sources'/src.name
        if not dst.exists():shutil.copyfile(src,dst)
        assert sha(src)==sha(dst)
    assert inventory()==read(OUT/'preflight/checks.json')['reused']
    ex=read(OUT/'execution.json')
    assert ex['training_candidates']==294912 and ex['independent_evaluations']==2376
    assert not ex['failures'] and not ex['reused_training_candidates']
    for c,t,s in jobs(NEW):
        p=folder(c,t,s)
        r=read(p/'summary.json')
        assert r['status']=='complete' and r['optimizer_steps']==expected_steps(c,4096)[0]
        assert r['replay_checks']==4096 and r['independent_policy_evaluations']==33
        for name,h in r['artifact_sha256'].items():assert sha(p/name)==h
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        list(pool.map(replay,jobs(NEW)))
    curves,ends,stats,times=tables()
    assert len(ends)==144 and len(curves)==4752
    figs.plot(curves)
    report(ends,stats,times)
    ready()
    capacity('post')
    checks=[read(OUT/'replay'/f'{c}_{t}_{s}.json') for c,t,s in jobs(NEW)]
    assert len(checks)==72 and all(x['passed'] and x['counts']['episodes']==2 for x in checks)
    for name in ('REPORT.md','figures/README.md'):
        import re
        doc=OUT/name
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if link!='audit.json':assert (doc.parent/link).is_file(),link
    assert sum(1 for _ in (OUT/'figures').glob('*.png'))==33
    write(OUT/'audit.json',dict(passed=True,new_runs=72,reused=72,training=294912,independent=2376,
        matches_2048=48,replays=144,reference_runs_preserved=True,capacity=True,figures=33,linked=24,
        sources={p.name:sha(p) for p in (OUT/'executed_sources').iterdir()},
        outputs={p.name:sha(p) for p in OUT.glob('*.csv')},report=sha(OUT/'REPORT.md')))
