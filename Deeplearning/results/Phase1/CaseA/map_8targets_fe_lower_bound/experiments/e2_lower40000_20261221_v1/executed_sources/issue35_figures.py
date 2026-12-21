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
from .issue35_data import *
from .issue35_analysis import point,csv_read,series

FIG=OUT/'figures'
COLORS={'E2':'#0072B2','E2-low':'#D55E00'}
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
                    if name=='controls':
                        ax.plot(x,[TARGETS[t][{'epsilon_l':0,'ps':2,'f0_l':3}[k]] for t in TARGETS],color='#222222',label='Target')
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
                    ax.set(xlabel='Condition',ylabel=label,xticks=range(3),xticklabels=['Target',*CONDITIONS],xlim=(-.5,2.5))
                    ax.text(.98,.98,t,ha='right',va='top',transform=ax.transAxes)
            save(fig,f'{role}_features','features',role=role)


def relative_and_distribution(rows):
    for role in ('final','selected'):
        with context():
            fig,axes=plt.subplots(1,3,figsize=(48,16));x=np.arange(8)
            for ax,key,label in zip(axes,('epsilon_l','ps','f0_l'),(r'$\varepsilon_l$ relative error [%]',r'$p_s$ relative error [%]',r'$f_{0,l}$ relative error [%]')):
                ax.axhline(0,color='#222222',label='Truth')
                for c in CONDITIONS:
                    mat=np.array([[float(next(r[key+'_relative_error_pct'] for r in rows if (r['target'],r['condition'],int(r['seed']),r['role'])==(t,c,s,role))) for t in TARGETS] for s in SEEDS])
                    m,sd=mat.mean(0),mat.std(0,ddof=1);ax.plot(x,m,color=COLORS[c],label=c);ax.fill_between(x,m-sd,m+sd,color=COLORS[c],alpha=STD_ALPHA)
                    for i in SEEDS:ax.scatter(x+(i-1)*.06,mat[i],color=COLORS[c],marker=('o','s','^')[i],s=65)
                ax.set(xlabel='Target',ylabel=label,xticks=x,xticklabels=list(TARGETS));ax.legend()
            save(fig,f'{role}_relative_controls','relative_controls',role=role)
    dist=csv_read(OUT/'force_distribution.csv')
    with context():
        fig,axes=plt.subplots(2,4,figsize=(56,28))
        for ax,t in zip(axes.ravel(),TARGETS):
            for c,offset in [('E2',-.12),('E2-low',.12)]:
                for s in SEEDS:
                    for i,phase in enumerate(('warmup','shared_entropy','ramp','hold')):
                        r=next(r for r in dist if (r['condition'],r['target'],int(r['seed']),r['phase'])==(c,t,s,phase))
                        x=i+offset+(s-1)*.035
                        ax.plot([x,x],[float(r['q25'])/1000,float(r['q75'])/1000],color=COLORS[c],alpha=.55)
                        ax.scatter(x,float(r['median'])/1000,marker=('o','s','^')[s],color=COLORS[c],s=80,label=c if i==s==0 else None)
            ax.axhline(49,color='#222222',label='Truth');ax.set_yscale('log')
            ax.set(xlabel='Training phase',ylabel=r'$f_{0,l}$ [$10^3$ coefficient]',xticks=range(4),xticklabels=['Random','257–2048','Ramp','Hold'])
            ax.text(.98,.98,t,transform=ax.transAxes,ha='right',va='top');ax.legend()
        save(fig,'force_distribution','distribution')


def transient_plots(rows):
    for t in ('T6','T7','T8'):
        with context():
            fig,axes=plt.subplots(2,2,figsize=(36,26))
            keys=['dominant_Hz','peak_db','rms_over_target_peak','T8_band_peak_db' if t=='T8' else 'spectral_centroid_Hz']
            labels=['Dominant peak [Hz]','Peak relative PSD [dB]','5 ms RMS / Target peak','4.23 kHz band peak [dB]' if t=='T8' else 'Spectral centroid [Hz]']
            for ax,key,label in zip(axes.ravel(),keys,labels):
                target=[r for r in rows if r['target']==t and r['condition']=='Target']
                x=np.array([float(r['time_s']) for r in target])
                ax.plot(x,[float(r[key]) if r[key]!='' else np.nan for r in target],color='#222222',label='Target')
                for c in CONDITIONS:
                    mat=np.array([[float(r[key]) if r[key]!='' else np.nan for r in rows if (r['target'],r['condition'],r['seed'],r['role'])==(t,c,str(s),'final')] for s in SEEDS])
                    for s in SEEDS:ax.plot(x,mat[s],color=COLORS[c],alpha=.45,marker=('o','s','^')[s],markersize=5)
                    mean=mat.mean(0);sd=mat.std(0,ddof=1);ax.plot(x,mean,color=COLORS[c],label=c);ax.fill_between(x,mean-sd,mean+sd,color=COLORS[c],alpha=STD_ALPHA)
                if key=='T8_band_peak_db':ax.axhline(-30,color='#666666',label='Band proxy threshold')
                ax.set(xlabel='Time [s]',ylabel=label,xlim=(x[0],x[-1]));ax.legend()
            save(fig,f'{t}_transient','transient',target=t,STFT_frame_count=29)


def all_figures():
    global MANIFEST
    FIG.mkdir(parents=True,exist_ok=True)
    MANIFEST=read(FIG/'manifest.json') if (FIG/'manifest.json').exists() else []
    for r in read(OLD/'figures/manifest.json'):
        if r['kind']=='spectrogram' and r['condition']=='E2':
            assert sha(ROOT/r['path'])==r['sha256']
            record=dict(r,reused=True)
            if not any(q['path']==record['path'] for q in MANIFEST):MANIFEST.append(record)
    write(FIG/'manifest.json',MANIFEST)
    for t in TARGETS:
        for role in ('final','selected'):spectrogram(t,'E2-low',role)
    learning(csv_read(OUT/'learning_curves.csv'))
    rows=csv_read(OUT/'endpoints.csv')
    endpoint_plots(rows);feature_plots(csv_read(OUT/'acoustic_features.csv'))
    relative_and_distribution(rows);transient_plots(csv_read(OUT/'transient_frames.csv'))
    lines=['# MAP8・外力下限比較図','','E2の16枚は#34からリンク利用。E2-lowの16枚は新規保存波形から作成。','']
    lines.extend(f'- [{Path(r["path"]).name}]({os.path.relpath(ROOT/r["path"],FIG)})' for r in MANIFEST)
    (FIG/'README.md').write_text('\n'.join(lines)+'\n')
