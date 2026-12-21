"""Publication figures generated from retained data only."""
import hashlib
import io
import os
import numpy as np
import matplotlib.pyplot as plt
from .plot_style import context,colorbar,STD_ALPHA
from .issue31_figures import validate_canvas
from .issue31_spectrograms import verify_panels
from .acoustic_views import display_psd,relative_db
from .issue34_data import *
from .issue34_analysis import point,csv_read,series

FIG=OUT/'figures'
COLORS=dict(D='#222222',E1='#0072B2',E2='#009E73',L1='#D55E00',L2='#CC79A7')
MANIFEST=None


def save(fig,name,kind,**metadata):
    global MANIFEST
    FIG.mkdir(parents=True,exist_ok=True)
    if MANIFEST is None:MANIFEST=read(FIG/'manifest.json') if (FIG/'manifest.json').exists() else []
    dpi=120 if kind=='spectrogram' else 100
    fig.set_dpi(dpi)
    audit=validate_canvas(fig)
    buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=dpi);plt.close(fig)
    data=buffer.getvalue();digest=hashlib.sha256(data).hexdigest()
    p=FIG/f'{name}.png'
    if p.exists():assert sha(p)==digest,p
    else:
        tmp=p.with_suffix('.tmp');tmp.write_bytes(data);os.replace(tmp,p)
    record=dict(path=str(p.relative_to(ROOT)),sha256=digest,kind=kind,**audit,**metadata)
    prior=next((r for r in MANIFEST if r['path']==record['path']),None)
    if prior is not None:assert prior==record
    else:MANIFEST.append(record);write(FIG/'manifest.json',MANIFEST)
    print(p.name,flush=True)


def spectrogram(t,c,role,paths=None,metrics=None):
    settings=read(BASE/'display_settings.json');limits=settings['color_limits_db']
    with np.load(target_path(t)) as z:f,times,psd,reference=display_psd(z['audio'])
    assert reference==settings['target_reference_psd'][t]
    refs=[];errors=[]
    with context(),plt.rc_context({'xtick.labelsize':46,'ytick.labelsize':46}):
        fig,axes=plt.subplots(2,2,figsize=(28,26))
        for ax,s in zip(axes.ravel(),(None,*SEEDS)):
            if s is None:power=psd;label='Target'
            else:
                p=point(c,t,s) if paths is None else paths[s]
                with np.load(p/f'{role}.npz') as z:ff,tt,power,_=display_psd(z['audio'])
                np.testing.assert_array_equal(f,ff);np.testing.assert_array_equal(times,tt)
                error=read(p/'metrics.json')[role]['acoustic_error']
                label=f'Seed {s}  |  '+r'$E_{\rm total}$'+f' = {error:.6f}'
                refs.append(dict(path=str((p/f'{role}.npz').relative_to(ROOT)),sha256=sha(p/f'{role}.npz')))
                errors.append(error)
            mesh=ax.pcolormesh(times,f/1000,relative_db(power,reference),shading='gouraud',cmap='magma',vmin=limits[0],vmax=limits[1],rasterized=True)
            ax.set(xlabel='Time [s]',ylabel='Frequency [kHz]',xlim=(times[0],times[-1]),ylim=(0,10),
                xticks=[.04,.08,.12,.16],yticks=[0,2,4,6,8,10])
            ax.set_xticklabels(['0.04','0.08','0.12','0.16']);ax.tick_params(labelsize=46,labelbottom=True,labelleft=True)
            ax.set_title(label,loc='left',fontsize=30,pad=20)
        bar=colorbar(fig,mesh,axes);bar.set_label('Relative PSD [dB]',fontsize=46,labelpad=28);bar.ax.tick_params(labelsize=46)
        fig.canvas.draw();verify_panels(fig,axes,times,limits)
        save(fig,f'{t}_{c}_{role}_spectrogram','spectrogram',target=t,condition=c,role=role,
            input_files=refs,seed_errors=errors,time_limits_s=times[[0,-1]].tolist(),target_reference_PSD=reference,
            axis_label_pt=46,tick_pt=46,db_limits=limits,time_shift_s=0,STFT_unchanged=True)


def learning(rows):
    for t in TARGETS:
        with context():
            fig,axes=plt.subplots(2,3,figsize=(54,30))
            for ax,k,label in zip(axes.ravel(),('E_total','E_spec','E_env','alpha','action_sd_2','E_total'),
                (r'$E_{\rm total}$',r'$E_{\rm spec}$',r'$E_{\rm env}$','Entropy coefficient',r'Action SD: $f_{0,l}$',r'$E_{\rm total}$ (seeds)')):
                for c in CONDITIONS:
                    mat=np.array([[float(r[k]) for r in rows if (r['target'],r['condition'],int(r['seed']))==(t,c,s)] for s in SEEDS])
                    x=np.arange(0,4097,128)
                    if ax is axes[1,2]:
                        for i,v in enumerate(mat):ax.plot(x,v,color=COLORS[c],marker=('o','s','^')[i],markersize=4,label=c if i==0 else None)
                    else:
                        mean=mat.mean(0);sd=mat.std(0,ddof=1)
                        ax.plot(x,mean,color=COLORS[c],label=c);ax.fill_between(x,mean-sd,mean+sd,color=COLORS[c],alpha=STD_ALPHA)
                ax.set(xlabel='Training trials',ylabel=label,xlim=(0,4096),xticks=[0,1024,2048,3072,4096]);ax.legend()
            save(fig,f'{t}_learning','learning',target=t,points=33,sample_sd_ddof=1)


def endpoint_plots(rows):
    for role in ('final','selected'):
        for keys,labels,name in [(('E_total','E_spec','E_env'),(r'$E_{\rm total}$',r'$E_{\rm spec}$',r'$E_{\rm env}$'),'errors'),
            (('epsilon_l','ps','f0_l'),(r'$\varepsilon_l$ [model units]',r'$p_s$ [model units]',r'$f_{0,l}$ [coefficient]'),'controls')]:
            with context():
                fig,axes=plt.subplots(1,3,figsize=(48,16));x=np.arange(8)
                for ax,k,label in zip(axes,keys,labels):
                    for c in CONDITIONS:
                        mat=np.array([[float(next(r[k] for r in rows if (r['target'],r['condition'],int(r['seed']),r['role'])==(t,c,s,role))) for t in TARGETS] for s in SEEDS])
                        mean=mat.mean(0);sd=mat.std(0,ddof=1)
                        ax.plot(x,mean,color=COLORS[c],label=c);ax.fill_between(x,mean-sd,mean+sd,color=COLORS[c],alpha=STD_ALPHA)
                        for s in SEEDS:ax.scatter(x+(s-1)*.05,mat[s],color=COLORS[c],marker=('o','s','^')[s],s=65)
                    ax.set(xlabel='Target',ylabel=label,xticks=x,xticklabels=list(TARGETS));ax.legend()
                save(fig,f'{role}_{name}',name,role=role)


def feature_plots(rows):
    for role in ('final','selected'):
        with context():
            fig,axes=plt.subplots(8,4,figsize=(64,76),sharey='col')
            for i,t in enumerate(TARGETS):
                for ax,key,label in zip(axes[i],('f0_Hz','SE','legacy_HNR_dB','SCI'),('F0 [Hz]','Spectral entropy','HNR [dB]','SCI')):
                    for j,c in enumerate(('Target',*CONDITIONS)):
                        group=[r for r in rows if r['target']==t and r['condition']==c and r['role']==('Target' if c=='Target' else role)]
                        valid=[]
                        for k,r in enumerate(group):
                            if r[key]=='' or (key=='SE' and r['SE_zero_gate_flag']=='True'):
                                ax.text(j,.03+.05*k,f'NA{r["seed"]}',transform=ax.get_xaxis_transform(),ha='center',fontsize=25)
                            else:
                                val=float(r[key]);valid.append(val)
                                ax.scatter(j+(k-1)*.12 if c!='Target' else j,val,color=COLORS.get(c,'#222222'),s=100,marker=('o','s','^')[k])
                        if len(valid)==3:ax.errorbar(j,np.mean(valid),yerr=np.std(valid,ddof=1),fmt='D',color=COLORS[c],capsize=6)
                    ax.set(xlabel='Condition',ylabel=label,xticks=range(6),xticklabels=['Target',*CONDITIONS],xlim=(-.5,5.5))
                    ax.text(.98,.98,t,ha='right',va='top',transform=ax.transAxes)
            save(fig,f'{role}_features','features',role=role)


def schedule_plots(rows):
    for t in TARGETS:
        with context():
            fig,axes=plt.subplots(3,3,figsize=(54,42))
            keys=('target_entropy','actor_lr','critic_lr','entropy_lr','alpha','squashed_entropy_mc',
                  'action_sd_0','action_sd_1','action_sd_2')
            labels=('Target entropy','Actor LR','Critic LR','Temperature LR','Temperature coefficient',
                    'Estimated policy entropy',r'Action SD: $\varepsilon_l$',r'Action SD: $p_s$',r'Action SD: $f_{0,l}$')
            for ax,k,label in zip(axes.ravel(),keys,labels):
                for c in CONDITIONS:
                    mat=np.array([[float(r[k]) for r in rows if (r['target'],r['condition'],int(r['seed']))==(t,c,s)] for s in SEEDS])
                    x=np.arange(0,4097,128);mean=mat.mean(0);sd=mat.std(0,ddof=1)
                    ax.plot(x,mean,color=COLORS[c],label=c)
                    ax.fill_between(x,mean-sd,mean+sd,color=COLORS[c],alpha=STD_ALPHA)
                ax.set(xlabel='Training trials',ylabel=label,xlim=(0,4096),xticks=[0,1024,2048,3072,4096]);ax.legend()
            save(fig,f'{t}_schedule_policy','schedule',target=t,points=33,sample_sd_ddof=1)
        with context():
            fig,axes=plt.subplots(2,3,figsize=(54,30))
            for ax,i,kind in zip(axes.ravel(),(0,1,2,0,1,2),('latent_mean',)*3+('latent_std',)*3):
                for c in CONDITIONS:
                    mat=np.array([[float(r[f'{kind}_{i}']) for r in rows if (r['target'],r['condition'],int(r['seed']))==(t,c,s)] for s in SEEDS])
                    x=np.arange(0,4097,128);mean=mat.mean(0);sd=mat.std(0,ddof=1)
                    ax.plot(x,mean,color=COLORS[c],label=c);ax.fill_between(x,mean-sd,mean+sd,color=COLORS[c],alpha=STD_ALPHA)
                ax.set(xlabel='Training trials',ylabel=f'Latent {"mean" if kind=="latent_mean" else "SD"} ({("epsilon","pressure","force")[i]})',xlim=(0,4096));ax.legend()
            save(fig,f'{t}_latent_policy','policy',target=t,points=33)


def diagnostics():
    data=csv_read(OUT/'critic_summary.csv')
    with context():
        fig,axes=plt.subplots(1,3,figsize=(48,16));x=np.arange(8)
        for ax,k,label in zip(axes,('RMSE','Spearman','candidate_maxQ_minus_actorQ'),('Q RMSE','Spearman correlation','Candidate max Q − Actor Q')):
            for c in CONDITIONS:
                mat=[]
                for t in TARGETS:
                    vals=[float(r[k]) for r in data if r['target']==t and r['condition']==c and r['role']=='final' and r['stratum']=='no_oracle' and r[k]!='']
                    mat.append((np.mean(vals) if vals else np.nan,np.std(vals,ddof=1) if len(vals)>1 else np.nan))
                m,sd=np.array(mat).T;ax.plot(x,m,color=COLORS[c],label=c);ax.fill_between(x,m-sd,m+sd,color=COLORS[c],alpha=STD_ALPHA)
            ax.set(xlabel='Target',ylabel=label,xticks=x,xticklabels=list(TARGETS));ax.legend()
        save(fig,'critic_all_targets','critic')
    with context():
        fig,axes=plt.subplots(2,5,figsize=(74,28))
        for j,c in enumerate(CONDITIONS):
            traces=[r for s in SEEDS for r in series(c,'T1',s)[0]]
            for ax,rows in zip(axes[:,j],([r for r in traces if 2049<=r['episodes']<=3072],[r for r in traces if r['episodes']>3072])):
                x=np.array([r['physical_controls'] for r in rows]);v=np.array([r['sustained_voiced'] for r in rows])
                ax.scatter(x[~v,3]/1000,x[~v,0]/1e6,s=8,alpha=.25,color='#888888')
                ax.scatter(x[v,3]/1000,x[v,0]/1e6,s=15,alpha=.5,color=COLORS[c])
                ax.set(xlabel=r'$f_{0,l}$ [$10^3$ coefficient]',ylabel=r'$\varepsilon_l$ [$10^6$ model units]',xlim=(49,800),ylim=(25,50))
                ax.text(.98,.98,f'{c}: {v.sum()}/{len(v)} sustained',transform=ax.transAxes,ha='right',va='top')
        save(fig,'T1_exploration','exploration',projection='all ps; ramp top, hold bottom')
    rows=csv_read(OUT/'retention.csv')
    with context():
        fig,axes=plt.subplots(1,2,figsize=(36,16));x=np.arange(8)
        for ax,k,label in zip(axes,('Final_minus_Selected_E','late_threshold_count'),('Final − Selected error','Late evaluations <= 0.10')):
            for c in CONDITIONS:
                mat=np.array([[float(next(r[k] for r in rows if (r['target'],r['condition'],int(r['seed']))==(t,c,s))) for t in TARGETS] for s in SEEDS])
                m=mat.mean(0);sd=mat.std(0,ddof=1);ax.plot(x,m,color=COLORS[c],label=c);ax.fill_between(x,m-sd,m+sd,color=COLORS[c],alpha=STD_ALPHA)
            ax.set(xlabel='Target',ylabel=label,xticks=x,xticklabels=list(TARGETS));ax.legend()
        save(fig,'retention','retention')


def all_figures():
    global MANIFEST
    FIG.mkdir(parents=True,exist_ok=True)
    MANIFEST=read(FIG/'manifest.json') if (FIG/'manifest.json').exists() else []
    old=read(OLD/'figures/manifest.json')
    for r in old:
        if r['kind']=='spectrogram' and r['condition']=='D':
            assert sha(ROOT/r['path'])==r['sha256']
            record=dict(r,reused=True)
            if not any(q['path']==record['path'] for q in MANIFEST):MANIFEST.append(record)
    write(FIG/'manifest.json',MANIFEST)
    for t in TARGETS:
        for c in NEW:
            for role in ('final','selected'):spectrogram(t,c,role)
    curves=csv_read(OUT/'learning_curves.csv')
    learning(curves);schedule_plots(curves)
    endpoint_plots(csv_read(OUT/'endpoints.csv'))
    feature_plots(csv_read(OUT/'acoustic_features.csv'));diagnostics()
    lines=['# MAP8・学習後半安定化の比較図','','Dの16枚は#33からリンク利用。E1/E2/L1/L2の64枚は新規保存波形から作成。','']
    lines.extend(f'- [{Path(r["path"]).name}]({os.path.relpath(ROOT/r["path"],FIG)})' for r in MANIFEST)
    (FIG/'README.md').write_text('\n'.join(lines)+'\n')
