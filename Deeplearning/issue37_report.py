"""Issue 37 Final comparison, saved-data figures and replay."""
from .issue37 import *
from .issue30_analysis import csv_write
from .issue32_analysis import csv_read
from .issue36_figures import (context, colorbar, STD_ALPHA, validate_canvas, verify_panels,
                              display_psd, relative_db, plt, Image, ERROR_LABELS, SEEDS)
FIG = OUT/'figures'
COLORS = {'SAC':'#D55E00','G2':'#0072B2','G8':'#009E73'}


def baseline():
    return [dict(condition='SAC',target=r['target'],seed=int(r['seed']),trial=int(r['trial']),
                 voiced=int(r['voiced']=='True'),failed=int(r['failed']=='True'),
                 epsilon=float(r['epsilon_l']),ps=float(r['ps']),fe=float(r['f0_l']),
                 **{key:float(r[key]) for key in ('E_total','E_spec','E_env','J','P_voice')})
            for r in csv_read(OLD/'learning_curves.csv') if r['condition']=='E2' and r['role']=='actor']


def point(c,t,s):
    return OUT/f'{c}_{s}'


def save(fig, stage, name, kind, **metadata):
    fig.set_dpi(120 if kind=='spectrogram' else 100)
    validate_canvas(fig)
    path = stage/f'{name}.png'
    fig.savefig(path,dpi=fig.dpi)
    plt.close(fig)
    with Image.open(path) as im:
        im.verify()
    return sha(path)

def spectrogram(t,c,role,stage):
    settings=read(BASE/'display_settings.json');limits=settings['color_limits_db']
    with np.load(target_path(t)) as z:f,times,psd,reference=display_psd(z['audio'])
    assert reference==settings['target_reference_psd'][t]
    refs=[];errors=[]
    with context(),plt.rc_context({'xtick.labelsize':46,'ytick.labelsize':46}):
        fig,axes=plt.subplots(2,2,figsize=(28,26))
        for ax,s in zip(axes.ravel(),(None,*SEEDS)):
            if s is None:power=psd;label='Target'
            else:
                p=point(c,t,s)
                with np.load(p/f'{t}_final.npz') as z:ff,tt,power,_=display_psd(z['audio'])
                np.testing.assert_array_equal(f,ff);np.testing.assert_array_equal(times,tt)
                error=next(r['E_total'] for r in read(p/'curve.json') if r['target']==t and r['trial']==4096)
                label=f'Seed {s}  |  '+r'$E_{\rm total}$'+f' = {error:.6f}'
                refs.append(dict(path=str((p/f'{t}_final.npz').relative_to(ROOT)),sha256=sha(p/f'{t}_final.npz')))
                errors.append(error)
            mesh=ax.pcolormesh(times,f/1000,relative_db(power,reference),shading='gouraud',cmap='magma',vmin=limits[0],vmax=limits[1],rasterized=True)
            ax.set(xlabel='Time [s]',ylabel='Frequency [kHz]',xlim=(times[0],times[-1]),ylim=(0,10),
                xticks=[.04,.08,.12,.16],yticks=[0,2,4,6,8,10])
            ax.set_xticklabels(['0.04','0.08','0.12','0.16']);ax.tick_params(labelsize=46,labelbottom=True,labelleft=True)
            ax.set_title(label,loc='left',fontsize=30,pad=20)
        bar=colorbar(fig,mesh,axes);bar.set_label('Relative PSD [dB]',fontsize=46,labelpad=28);bar.ax.tick_params(labelsize=46)
        fig.canvas.draw();verify_panels(fig,axes,times,limits)
        return save(fig,stage,f'{t}_{c}_{role}_spectrogram','spectrogram',target=t,condition=c,role=role,
            input_files=refs,seed_errors=errors,time_limits_s=times[[0,-1]].tolist(),target_reference_PSD=reference,
            axis_label_pt=46,tick_pt=46,db_limits=limits,time_shift_s=0,STFT_unchanged=True)


def draw(rows, stage):
    stage.mkdir(exist_ok=True)
    lookup = {(r['target'],r['condition'],r['seed'],r['trial']):r for r in rows}
    steps = np.arange(0,4097,128)
    def line(ax,c,targets,x,values):
        mean,sd = values.mean(0),values.std(0,ddof=1)
        ax.plot(x,mean,label=c,color=COLORS[c])
        ax.fill_between(x,mean-sd,mean+sd,color=COLORS[c],alpha=STD_ALPHA,linewidth=0)
    for t in TARGETS:
        with context():
            fig,ax = plt.subplots(figsize=(21,15))
            for c in COLORS:
                if (t,c,0,0) in lookup:
                    line(ax,c,[t],steps,np.array([[lookup[t,c,s,n]['E_total'] for n in steps] for s in SEEDS]))
            ax.set(xlabel='Training trials per goal',ylabel=ERROR_LABELS[0],xlim=(0,4096),
                   xticks=steps[::8])
            ax.legend()
            save(fig,stage,f'{t}_learning','learning')
    with context():
        fig,axes = plt.subplots(1,3,figsize=(48,16))
        for ax,key,label in zip(axes,['E_total','E_spec','E_env'],ERROR_LABELS):
            for c in COLORS:
                ts = [t for t in TARGETS if (t,c,0,0) in lookup]
                if not ts:
                    continue
                x = np.array([list(TARGETS).index(t) for t in ts])
                values = np.array([[lookup[t,c,s,4096][key] for t in ts] for s in SEEDS])
                line(ax,c,ts,x,values)
                for s in SEEDS:
                    ax.scatter(x+(s-1)*.05,values[s],color=COLORS[c],marker='os^'[s],s=75)
            ax.set(xlabel='Target',ylabel=label,xticks=range(8),xticklabels=list(TARGETS))
            ax.legend()
        save(fig,stage,'final_errors','errors')


def temporal(x,t):
    """Dominant frequency and lower partial near half the late dominant frequency."""
    f,time_bins,power = display_psd(x)[:3]
    centers = time_bins - time_bins[0] + (0.2-np.ptp(time_bins))/2
    main = f[np.argmax(power,axis=0)]
    ref = np.median(main[centers>.12])
    mask = (f>=.45*ref)&(f<=.55*ref)
    ratio = power[mask].max(0)/max(power.max(),1e-30) if mask.any() and ref>0 else np.zeros_like(main)
    active = ratio>=.01
    return dict(early_Hz=float(np.median(main[centers<.03])),
                middle_Hz=float(np.median(main[(centers>=.03)&(centers<.06)])),
                late_Hz=float(ref),half_onset_ms=float(centers[active][0]*1000) if active.any() else '',
                half_ms=float(active.sum()*np.diff(centers).mean()*1000))


def finalize():
    import csv
    rows = baseline()
    assert len(rows)==792
    states = []
    for c,s in JOBS:
        p = point(c,None,s)
        k = len(GROUPS[c])
        info = read(p/'done.json')
        states.append(info)
        assert info['trials']==4096*k and info['updates']==3840*k and info['evaluations']==33*k
        trace = np.load(p/'trace.npz')['history']
        assert all(sorted(block)==sorted(GROUPS[c]) for block in trace['goal'].reshape(-1,k))
        actor = agent_for(np.load(OUT/'features.npy'),s,k*256).actor
        actor.load_state_dict(torch.load(p/'actor.pt',weights_only=True))
        for r in read(p/'curve.json'):
            t = r['target']
            if r['trial']==4096:
                a = actor.predict(obs(t),deterministic=True)[0]
                np.testing.assert_array_equal(a,r['action'])
                env = FactorEnv(t,'D')
                assert play(env,a)=={key:r[key] for key in play_keys}
                np.testing.assert_array_equal(env.last_values['audio'],np.load(p/f'{t}_final.npz')['audio'])
                env.close()
            rows.append(r)
    assert len(rows)==1782 and len({(r['condition'],r['target'],r['seed'],r['trial']) for r in rows})==1782
    csv_write(OUT/'curves.csv',rows)
    ends = []
    stats = []
    diagnostics = []
    index = ['# Final','', 'SAC = #34 E2。全曲線は3 seed平均±標本SD。','']
    report = ['# Issue #37 目標条件付きSAC — Final','',
              '[図](figures/README.md) · [条件](PLAN.md) · [seed比較](final.csv) · [集計](summary.csv) · [時間診断](temporal.csv) · [監査](audit.json)','',
              '単音SACは24本を再利用（98304候補、92160更新、792評価）。G2は24576候補、23040更新、198評価。G8は98304候補、92160更新、792評価。各音4096候補。再生監査30音。', '',
              '各条件の共有Actorは各seedで1つ。特徴入力に伴うパラメータ増を含む構成比較。0.10は探索用閾値で聴覚一致率ではない。', '',
              '|Goal|条件|Final平均±標本SD|≤0.10|対SAC改善seed|悪化seed|閾値到達後のFinal逸脱seed|',
              '|---|---|---|---|---|---|---|']
    for t in TARGETS:
        link = OLD/'figures'/f'{t}_E2_final_spectrogram.png'
        assert link.exists()
        links = [f'[{t} SAC]({os.path.relpath(link,FIG)})',f'[学習]({t}_learning.png)']
        base = {}
        if t in ('T6','T7','T8'):
            diagnostics.append(dict(target=t,condition='Target',seed='',**temporal(target_data(t)[0],t)))
        for c in COLORS:
            group = []
            for s in SEEDS:
                curve = sorted([r for r in rows if (r['condition'],r['target'],r['seed'])==(c,t,s)],key=lambda r:r['trial'])
                if not curve:
                    continue
                assert [r['trial'] for r in curve]==list(range(0,4097,128))
                final = curve[-1]
                if c=='SAC':
                    base[s] = final['E_total']
                first = next((r['trial'] for r in curve if r['E_total']<=.10),None)
                row = dict(final,first=first,delta=final['E_total']-base[s],success=int(final['E_total']<=.1),
                           lost=int(first is not None and final['E_total']>.1))
                group.append(row)
                ends.append(row)
                if t in ('T6','T7','T8'):
                    wave = (OLD/f'runs/E2/{t}/seed_{s}/points/step_04096/final.npz' if c=='SAC'
                            else point(c,t,s)/f'{t}_final.npz')
                    diagnostics.append(dict(target=t,condition=c,seed=s,**temporal(np.load(wave)['audio'],t)))
            if not group:
                continue
            if c!='SAC':
                links.append(f'[{c}]({t}_{c}_final_spectrogram.png)')
            values = [r['E_total'] for r in group]
            stat = dict(target=t,condition=c,mean=np.mean(values),sd=np.std(values,ddof=1),
                        success=sum(r['success'] for r in group),voiced=sum(r['voiced'] for r in group))
            stats.append(stat)
            ids = lambda field: ','.join(str(r['seed']) for r in group if field(r)) or '—'
            report.append(f"|{t}|{c}|{stat['mean']:.6f} ± {stat['sd']:.6f}|{stat['success']}/3|"+
                          '|'.join(ids(fn) for fn in (lambda r:r['delta']<0,lambda r:r['delta']>0,lambda r:r['lost']))+'|')
        index.append(' · '.join(links)+'\n')
    csv_write(OUT/'final.csv',ends)
    csv_write(OUT/'summary.csv',stats)
    csv_write(OUT/'temporal.csv',diagnostics)
    assert len(ends)==54
    draw(rows,FIG)
    for c,goals in GROUPS.items():
        for t in goals:
            spectrogram(t,c,'final',FIG)
    index.append('[Final誤差](final_errors.png)')
    (FIG/'README.md').write_text('\n'.join(index))
    report.extend(['','## 時間構造の補助診断','',
                   'T6/T8は各音の後半優勢周波数の半分±10%にピーク比−20 dB以上の成分がある初回時刻と累積時間（ms）。T7は冒頭30 msと次の30 msの優勢周波数中央値（Hz）。無検出は空欄。スペクトログラムで確認するための近似で、分岐や制御値の一意性は判定できない。',''])
    for d in diagnostics:
        v = (d['early_Hz'],d['middle_Hz']) if d['target']=='T7' else (d['half_onset_ms'],d['half_ms'])
        report.append("- {target} {condition} {seed}  ".format(**d)+' / '.join('—' if x=='' else f'{x:.1f}' for x in v))
    for t in GROUPS['G2']:
        diff = [r['mean'] for r in stats if r['target']==t]
        report.append(f"\n{t} のG2−G8平均差 {diff[1]-diff[2]:+.6f}。")
    success = sum(r['success'] for r in ends if r['condition']=='G8')
    report.append(f"\nG8達成 {success}/24。Goal数と集合構成が同時に異なるため因果解釈は保留。"+
                  ('次は類似・異種の4音で組合せ依存性を調べ、Case Bへの移行を検討する。' if success>=23 else
                   'Case B移行前に類似・異種の4音比較と段階学習で保持を調べる。')+' 追加実験は未実施。')
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n')
    files = [p for p in OUT.rglob('*') if p.is_file() and p.name!='audit.json']
    assert len(list(FIG.glob('*.png')))==19 and max(p.stat().st_size for p in files)<100000000
    assert protected()==read(OUT/'manifest.json')['protected']
    write(OUT/'audit.json',dict(passed=True,runs=states,training=sum(x['trials'] for x in states),
                               evaluation=990,replays=30,old_unchanged=True,images=19,
                               files={str(p.relative_to(OUT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}))


play_keys = ('E_total','E_spec','E_env','J','P_voice','voiced','failed','action','epsilon','ps','fe')
