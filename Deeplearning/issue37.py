"""One-step shared Goal SAC. Replay stores the goal index only as a lookup key."""
import os, sys, random, signal, time, resource, json, tempfile, fcntl
from pathlib import Path
import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.logger import Logger
from .result_paths import ROOT
from .issue34_data import TARGETS, target_data, target_path, sha, schedule, OUT as OLD, read, BASE
from .issue34_training import FactorEnv, actual_schedule
from .acoustics import spectrum
from .model import LIBRARY

OUT = ROOT/'results/Phase1/CaseA/map_8targets_gcrl/experiments/shared_20261225_v2'
GROUPS = {'G2': ('T6','T8'), 'G8': tuple(TARGETS)}
JOBS = [(c,s) for c in GROUPS for s in range(3)]
CACHE = ROOT/'.issue37-work'
torch.set_num_threads(1)


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)


def features():
    from scipy.interpolate import RegularGridInterpolator
    spectra, envelopes, peaks = [], [], []
    for t in TARGETS:
        x = target_data(t)[0]
        f, times, power = spectrum(x, 50000)
        spectra.append(power)
        envelopes.append([np.sqrt(np.mean(a*a)) for a in np.array_split(x,32)])
        peaks.append(abs(x).max())
    ref = np.max(spectra)
    grid = np.meshgrid(np.linspace(0,f[-1],128), np.linspace(*times[[0,-1]],32), indexing='ij')
    db = np.clip(10*np.log10(np.maximum(np.array(spectra)/ref,1e-8)), -80,0)
    maps = [RegularGridInterpolator((f,times),a)(tuple(grid)).flatten() for a in db]
    table = np.column_stack((np.array(maps)/80+1,np.array(envelopes)/max(peaks),
                             np.array(peaks)/max(peaks))).astype('f')
    assert table.shape == (8,4129) and np.isfinite(table).all()
    return table, dict(psd_max=float(ref),peak=float(max(peaks)),times=times.tolist())


class Lookup(BaseFeaturesExtractor):
    def __init__(self, observation_space, table):
        super().__init__(observation_space, 4137)
        self.register_buffer('goals',torch.tensor(table))

    def forward(self, obs):
        return torch.cat((obs[:,:8],self.goals[obs[:,8].long()]),1)


def obs(t):
    return np.array([-1,0,0,0,0,0,0,0,list(TARGETS).index(t)],dtype='f')


def play(env, a):
    np.testing.assert_array_equal(env.reset()[0],obs(env.target_id)[:8])
    _,r,end,trunc,i = env.step(a)
    assert end and not trunc and r == -i['J']
    comp = i['acoustic_components']
    return dict(E_total=i['acoustic_error'], E_spec=comp['log_spectral'], E_env=comp['envelope'],
                J=i['J'], P_voice=i['P_voice'], voiced=int(i['sustained_voiced']),
                failed=int(i['failed']), action=a.tolist(),
                **dict(zip(('epsilon','ps','fe'),env.decode(a)[env.indices].tolist())))


def agent_for(table, seed, warm):
    import gymnasium as gym
    env = gym.Env()
    env.observation_space = spaces.Box(-1,7,(9,),np.float32)
    env.action_space = spaces.Box(-1,1,(3,),np.float32)
    agent = SAC('MlpPolicy',env,seed=seed,device='cpu',learning_starts=warm,
                buffer_size=50000,batch_size=32,gamma=1.,ent_coef='auto_0.01',
                policy_kwargs=dict(net_arch=[128,128],features_extractor_class=Lookup,
                                   features_extractor_kwargs=dict(table=table)))
    agent.set_logger(Logger(None,[]))
    return agent


def train(c,s,root=OUT,budget=4096,warm=256,interval=128,interrupt=None):
    p = root/f'{c}_{s}'
    p.mkdir(parents=True,exist_ok=True)
    if (p/'done.json').exists():
        return
    goals = GROUPS[c]
    k = len(goals)
    rng = np.random.default_rng(37000+100*k+s)
    agent = agent_for(np.load(root/'features.npy'),s,warm*k)
    rb = agent.replay_buffer
    train_env = {t:FactorEnv(t,'D') for t in goals}
    test = {t:FactorEnv(t,'D') for t in goals}
    cp = CACHE/root.name/f'{c}_{s}.pt'
    cp.parent.mkdir(parents=True,exist_ok=True)
    rows, history, elapsed = [], [], 0.
    if cp.exists():
        state = torch.load(cp,weights_only=False)
        agent.set_parameters(state['params'])
        agent.log_ent_coef.data.copy_(state["alpha"])
        agent.replay_buffer = rb = state['buffer']
        agent._n_updates = state['updates']
        rng.bit_generator.state = state['order']
        torch.set_rng_state(state['torch'])
        np.random.set_state(state['numpy'])
        random.setstate(state['python'])
        rows,history,elapsed = state['rows'],state['history'],state['elapsed']
        n = len(history)
        status = read(p/'progress.json')
        del state
    start = time.monotonic()
    stop = False
    def pause(*args):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM,pause)
    for epoch in range(len(history)//k + int(cp.exists()),budget+1):
        if epoch:
            for t in rng.permutation(goals):
                n = len(history)+1
                agent.num_timesteps = n
                x = obs(t)
                a = np.random.uniform(-1,1,3).astype('f') if n<=warm*k else agent.predict(x)[0]
                result = play(train_env[t],a)
                rb.add(x,x,a,np.array([-result['J']]),np.array([True]),[{}])
                history.append((str(t),result['J'],result['failed']))
                if n>warm*k:
                    agent.target_entropy = schedule('E2',n/k)['target_entropy']
                    agent.train(1,32)
                    assert actual_schedule(agent)==schedule('E2',n/k)
        n = epoch*k
        assert agent._n_updates==max(0,n-warm*k)
        if epoch%interval==0:
            for t in goals:
                a = agent.predict(obs(t),deterministic=True)[0]
                rows.append(dict(condition=c,target=t,seed=s,trial=epoch,**play(test[t],a)))
                if epoch==budget:
                    np.savez_compressed(p/f'{t}_final.npz',audio=test[t].last_values['audio'])
        if (budget==4096 and epoch==4) or epoch%interval==0 or stop or epoch==interrupt:
            assert rb.pos==n and rb.dones[:n].all()
            np.testing.assert_array_equal(rb.observations[:n,0,8],[list(TARGETS).index(h[0]) for h in history])
            np.testing.assert_array_equal(rb.rewards[:n,0],np.array([-h[1] for h in history],'f'))
            status = dict(pid=os.getpid(),trials=n,updates=agent._n_updates,
                          seconds=elapsed+time.monotonic()-start,rss_kib=resource.getrusage(0).ru_maxrss,
                          schedule=actual_schedule(agent),evaluations=len(rows))
            write(p/'progress.json',status)
            if epoch%512==0 or stop or epoch==interrupt:
                tmp = cp.with_suffix('.tmp')
                torch.save(dict(alpha=agent.log_ent_coef.detach(),params=agent.get_parameters(),buffer=rb,updates=agent._n_updates,
                                order=rng.bit_generator.state,torch=torch.get_rng_state(),numpy=np.random.get_state(),
                                python=random.getstate(),rows=rows,history=history,elapsed=status['seconds']),tmp)
                tmp.replace(cp)
            if (stop or epoch==interrupt) and epoch<budget:
                return
    torch.save(agent.actor.state_dict(),p/'actor.pt')
    write(p/'curve.json',rows)
    np.savez_compressed(p/'trace.npz',history=
                        np.array(history,dtype=[('goal','U2'),('J','f8'),('failed','i1')]),actions=rb.actions[:n,0])
    write(p/'done.json',dict(status,failures=sum(h[2] for h in history),
                            parameters={name:sum(v.numel() for v in net.parameters())
                                        for name,net in [('actor',agent.actor),('critic',agent.critic)]}))
    for env in (*train_env.values(),*test.values()):
        env.close()


def smoke():
    with tempfile.TemporaryDirectory(dir='/tmp') as d:
        table,meta = features()
        for name in ('straight','restart'):
            root = Path(d)/name
            root.mkdir()
            np.save(root/'features.npy',table)
            for c in GROUPS:
                args = (c,0,root,5,2,5)
                if name=='restart':
                    train(*args,interrupt=3)
                train(*args)
                p = root/f'{c}_0'
                q = Path(d)/'straight'/p.name
                assert read(p/'curve.json')==read(q/'curve.json')
                actor = agent_for(table,0,1).actor
                actor.load_state_dict(torch.load(p/'actor.pt',weights_only=True))
                for row in read(p/'curve.json')[-len(GROUPS[c]):]:
                    np.testing.assert_array_equal(actor.predict(obs(row['target']),deterministic=True)[0],row['action'])
                for key in np.load(p/'trace.npz'):
                    np.testing.assert_array_equal(np.load(p/'trace.npz')[key],np.load(q/'trace.npz')[key])
                print(name,c,flush=True)
                (CACHE/root.name/f'{c}_0.pt').unlink()


if __name__=='__main__' and sys.argv[1]=='smoke':
    smoke()


def protected():
    files = [target_path(t) for t in TARGETS]+[OLD/'learning_curves.csv',LIBRARY]
    files.extend((OLD/'figures').glob('*_E2_final_spectrogram.png'))
    for p in (OLD/'runs/E2').glob('*/seed_*'):
        files.extend([p/'curve.json.gz',p/'points/step_04096/final.npz',p/'points/step_04096/final.pt'])
    return {str(p.relative_to(ROOT)):sha(p) for p in files}


def prepare():
    from .issue34_data import config
    from .issue30_data import OUT as targets
    from .issue33_data import BETA
    from .issue37_report import draw, baseline
    import inspect
    assert not (OUT/'manifest.json').exists()
    m = read(OLD/'manifest.json')
    assert config('E2')==m['settings']['E2'] and BETA==.2
    assert sha(LIBRARY)==m['native_library_sha256']
    assert sha(inspect.getfile(SAC))==m['installed_SAC_source_sha256']
    for name in ['acoustics.py','native/model.cpp','constant020_env.py','issue33_training.py','issue33_data.py']:
        assert sha(ROOT/name)==m['source_sha256'][name]
    table,meta = features()
    assert np.unique(table,axis=0).shape[0]==8
    agent = agent_for(table,0,512)
    for net in (agent.actor,agent.critic,agent.critic_target):
        np.testing.assert_array_equal(net.features_extractor(torch.tensor(np.stack(list(map(obs,TARGETS))))).numpy()[:,8:],table)
    checks = {}
    for t in TARGETS:
        assert sha(target_path(t))==read(targets/'manifest.json')['target_sha256'][t]
        x = target_data(t)[0]
        f,times,power = spectrum(x,50000)
        raw = np.clip(10*np.log10(np.maximum(power/meta['psd_max'],1e-8)),-80,0)
        import scipy.ndimage as ndi
        restored = ndi.map_coordinates(table[obs(t)[8].astype(int),:4096].reshape(128,32),
                    np.meshgrid(f/f[-1]*127,(times-times[0])/np.ptp(times)*31,indexing='ij'),order=1,mode='nearest')
        correlation = float(np.corrcoef(raw.flatten(),restored.flatten())[0,1])
        assert correlation>.85
        old,new = FactorEnv(t,'D'),FactorEnv(t,'D')
        for a in (np.full(3,-1.),np.ones(3),np.array([.12,-.3,.6])):
            old.reset()
            _,reward,_,_,info = old.step(a)
            r = play(new,a)
            np.testing.assert_array_equal(old.last_values['audio'],new.last_values['audio'])
            np.testing.assert_array_equal(old.last_values['physical_controls'],new.last_values['physical_controls'])
            assert (r['J'],r['E_total'],r['P_voice'],r['E_spec'],r['E_env'])==(
                -reward,info['acoustic_error'],info['P_voice'],info['acoustic_components']['log_spectral'],info['acoustic_components']['envelope'])
        checks[t] = dict(correlation=correlation,peak=float(abs(x).max()),feature_range=[float(table[int(obs(t)[8])].min()),float(table[int(obs(t)[8])].max())])
        old.close()
        new.close()
    with tempfile.TemporaryDirectory() as d:
        draw(baseline(),Path(d))
    smoke()
    OUT.mkdir(parents=True,exist_ok=True)
    np.save(OUT/'features.npy',table)
    np.savetxt(OUT/'features.csv',table,delimiter=',',fmt='%.9g')
    (OUT/'PLAN.md').write_text("""# Issue #37 共通Goal SAC（Finalのみ）

G2=T6,T8、G8=T1–T8。各seed 0–2で独立、順序RNG=37000+100K+seed、K試行ごとに全音を乱順で1回。
#34 E2の固定物理・報酬・128×128 SACを継承。warmup 256K、entropy −3→−6 (2048K–3072K)、4096K終了。
音響入力は全8音共通最大PSD基準のacoustics.spectrum、−80〜0 dBを[0,1]へ変換、
0〜10 kHz内の最終実測bin、実測時刻の両端まで128×32へ双線形補間（周波数優先）。
32等分RMSとpeakを全音共通最大peakで割る。時間構造・絶対振幅を残す初期案。最適性は未検証。
行順T1–T8。Actorと双子Qは8初期値＋4129特徴を受け取る。Replayは参照キー保持、全遷移終端。
各128Kで全Goal評価。学習122880、評価990、最終再生30。単音は#34既存24本のみ。追加探索なし。
""")
    write(OUT/'manifest.json',dict(settings=config('E2'),groups=GROUPS,metadata=meta,checks=checks,
        sources={p.name:sha(p) for p in ROOT.glob('issue37*.py')},protected=protected(),
        table=sha(OUT/'features.npy'),plan=sha(OUT/'PLAN.md'),smoke='G2/G8 uninterrupted vs resumed matched; deterministic reload passed',
        preflight_sounds=dict(equivalence=48,smoke_train=100,smoke_eval=40),preflight=True))


def main():
    import subprocess
    lock = (CACHE/'study.lock').open('a')
    if sys.argv[1]!='worker': fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if sys.argv[1]=='prepare':
        prepare()
        return
    m = read(OUT/'manifest.json')
    assert m['preflight'] and protected()==m['protected'] and sha(OUT/'features.npy')==m['table']
    assert all(sha(ROOT/name)==h for name,h in m['sources'].items())
    if sys.argv[1]=='worker':
        train(sys.argv[2],int(sys.argv[3]))
        return
    assert sys.argv[1]=='run'
    jobs = {}
    for c,s in JOBS:
        if not (OUT/f'{c}_{s}/done.json').exists():
            jobs[f'{c}_{s}'] = subprocess.Popen([sys.executable,'-m','Deeplearning.issue37','worker',c,str(s)])
    write(OUT/'job.json',dict(pid=os.getpid(),started=time.time(),workers={k:v.pid for k,v in jobs.items()}))
    codes = {k:v.wait() for k,v in jobs.items()}
    write(OUT/'exit.json',codes)
    assert not any(codes.values()) and all((OUT/f'{c}_{s}/done.json').exists() for c,s in JOBS)
    from .issue37_report import finalize
    finalize()


if __name__=='__main__' and sys.argv[1]!='smoke':
    main()
