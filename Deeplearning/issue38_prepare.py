"""Pre-registration checks. Smoke data and full continuation states are local."""
from .issue38_training import *
from .issue33_data import transform,inverse,score,LOW,HIGH
from .issue30_env import MapTargetEnv
from .model import LIBRARY
from .issue36_training import make_agent as legacy
from .issue36_capacity import git,objects,LIMIT


def inventory():
    m=read(PRIOR/'manifest.json')
    assert read(PRIOR/'final_audit.json')['passed']
    assert m['installed_SB3_sha256']==installed_hashes()
    assert m['native_library_sha256']==sha(LIBRARY) and m['settings']['TD3']==reference_config('TD3')
    for name,h in m['source_sha256'].items():
        assert h==sha(PRIOR/'executed_sources'/name)
        if name not in ('issue36_analysis.py','issue36_figures.py'):
            assert sha(ROOT/name)==h,name
    assert read(FIRST/'manifest.json')['native_library_sha256']==sha(LIBRARY)
    refs=[]
    for t in TARGETS:
        assert sha(target_path(t))==m['target_sha256'][t]==read(FIRST/'manifest.json')['target_sha256'][t]
        for s in SEEDS:
            for c in ('SAC0','SAC','B'):
                p=folder(c,t,s)
                z=read(p/'summary.json')
                assert z['status']=='complete' and z['target_sha256']==sha(target_path(t))
                for f,h in z['artifact_sha256'].items():assert sha(p/f)==h,(p,f)
                assert [q['episodes'] for q in read(p/'curve.json.gz')]==list(range(0,4097,128))
                assert len(read(p/'training_trace.json.gz'))==4096
                if c=='B':
                    assert not list(p.rglob('*02048*.pt'))
                    assert read(p/'config.json')['settings']==reference_config('TD3')
                    assert z['optimizer_steps']==expected_steps('B',4096)[0]
                if c=='SAC0':assert read(p/'config.json')['settings']['warmup_episodes']==16
                refs.append(dict(method=c,target=t,seed=s,path=str(p.relative_to(ROOT)),summary=sha(p/'summary.json')))
    return refs


def checks():
    torch.set_num_threads(1)
    settings={}
    expected=read(folder('B','T1',0)/'config.json')['effective_hyperparameters']
    for c in END:
        env=FactorEnv('T1','A' if c=='A' else 'D')
        a=make_agent(c,0,env)
        eff=effective(a,'TD3')
        assert eff==dict(expected,learning_starts=a.learning_starts)
        settings[c]=dict(effective=eff,network=geometry(a,'TD3'))
        a._last_obs=a.get_env().reset()
        for n in range(1,4097):
            a.num_timesteps=n-1
            a._sample_action(a.learning_starts,a.action_noise)
            value=END[c] if n>=3072 else .1 if n<=2048 else .1+(n-2048)/1024*(END[c]-.1)
            assert a.sample_record==(n,value,n<=a.learning_starts)
            np.testing.assert_array_equal(a.action_noise._sigma,[value]*3)
        env.close()
    write(OUT/'preflight/effective_settings.json',settings)
    for a in (LOW,HIGH,(LOW+HIGH)/2):
        for cond in ('A','D'):
            np.testing.assert_allclose(transform(inverse(np.insert(a,1,3.5e7),cond),cond),a)
    assert score(.1,.2,True,False,False,'D')['J']==score(.1,.2,True,False,False,'A')['J']+.2
    assert score(.1,.2,True,False,True,'D')['J']==1e6
    for t in TARGETS:
        envs=[MapTargetEnv(t),FactorEnv(t,'A'),FactorEnv(t,'D')]
        raw=np.array([.25,-.1,2*(196000.-49000.)/751000.-1])
        other=inverse(np.insert(transform(raw,"A"),1,3.5e7),"D")
        assert transform(raw,'A')[2]!=transform(raw,'D')[2]
        results=[episode(e,action=x) for e,x in zip(envs,[raw,raw,other])]
        m,v=results[0]
        for i,w in results[1:]:
            np.testing.assert_array_equal(w['audio'],v['audio'])
            assert i['acoustic_components']==m['acoustic_components'] and i['acoustic_error']==m['acoustic_error']
        assert results[1][0]['weighted_loss']==m['weighted_loss']
        for e in envs:e.close()


def prepare():
    assert not (OUT/'manifest.json').exists()
    refs=inventory()
    checks()
    work=CACHE/'validated'
    for c,n in [('A',32),('C',264),('D',264)]:
        args=(c,'T1',0,n)
        p=folder(*args[:3],work)
        r=run_segment(*args,output=work,smoke=True,pause_at=n-3)
        assert r['status']=='paused',r['failure']
        r=run_segment(*args,output=work,smoke=True)
        assert r['optimizer_steps']==expected_steps(c,n)[0]
        rows=read(p/'training_trace.json.gz')
        if c!='A':
            b=folder('B','T1',0)
            assert [dict(x,sigma=.1) for x in read(b/'training_trace.json.gz')[:n]]==rows
            assert [x['learner_after'] for x in read(p/'curve.json.gz')]==[x['learner_after'] for x in read(b/'curve.json.gz')[:3]]
    write(OUT/'preflight/checks.json',dict(passed=True,reused=refs,training=560,evaluation=8,physical=24,prior_interrupted={'training':293,'evaluation':5,'physical':24,'reason':'source hash guard rejected smoke restart during scheduler edit'},
        noise_samples_without_physics=16384,resumed=True,prefix_264=True))


def freeze():
    passed=read(OUT/'preflight/checks.json')
    assert passed['passed'] and not (OUT/'manifest.json').exists()
    plan=OUT/'PLAN.md'
    plan.write_text("""# Issue 38 — Case A MAP8 単音比較

[依頼原文](issue.json) を仕様とする。T1–8 × seed 0–2。#30 SAC当初、#34 SAC E2、#36 TD3 Bは読取専用。
Bの2048完全状態がないためA/C/Dは全て独立初期化。C/DはBの2048までの行動・報酬・評価・学習器署名を照合。
学習72×4096=294912、独立決定論評価72×33=2376、再生144音。事前試験は別会計。
Aは16試行線形β0、B/C/Dは256試行対数β0.2。候補nの採取直前に外部行動ノイズのみ設定。
A/Bは0.1、C/Dは2048まで0.1、3072まで線形、以後0.03/0.01。target smoothing 0.2/0.5固定。
128試行毎と初期に評価。Final優先、Selectedは最小Jの初回。≤0.10件数降順、同数時は平均E昇順。
事後追加条件なし。時間構造は保存PSDの時間帯別診断とスペクトログラムを使用。
""")
    inputs=[plan,OUT/'issue.json',OUT/'preflight/checks.json',OUT/'preflight/effective_settings.json',
            PRIOR/'manifest.json',FIRST/'manifest.json',LIBRARY,*[target_path(t) for t in TARGETS]]
    inputs.extend(ROOT/n for n in read(PRIOR/'manifest.json')['source_sha256'] if n not in ('issue36_analysis.py','issue36_figures.py'))
    inputs.extend(ROOT/r['path']/'summary.json' for r in passed['reused'])
    inputs.extend(ROOT/n for n in hashes())
    for name in hashes():
        import shutil
        (OUT/'executed_sources').mkdir(exist_ok=True)
        shutil.copyfile(ROOT/name,OUT/'executed_sources'/name)
    write(OUT/'manifest.json',dict(passed=True,sources=hashes(),inputs={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        settings={c:config(c) for c in END},prefix_reused=False,new_runs=72,
        targets={t:sha(target_path(t)) for t in TARGETS},installed=installed_hashes()))
