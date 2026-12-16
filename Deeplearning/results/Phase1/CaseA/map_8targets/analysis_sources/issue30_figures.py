"""Compact aggregate plots; shared scientific style and measured points only."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from .plot_style import context,colorbar,STD_ALPHA
from .acoustic_views import display_psd,relative_db,rms_envelope
from .issue30_data import OUT,TARGETS,SEEDS,target_data,folder,read,write,sha

ITEMS=[]
COLORS=['#0072B2','#D55E00','#009E73']

def label(ax,text):ax.text(.025,.96,text,transform=ax.transAxes,fontsize=29,ha='left',va='top',bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
def save(fig,name,**meta):
    fig.canvas.draw()
    for ax in fig.axes:
        assert not ax.get_title() and not any(g.get_visible() for g in ax.get_xgridlines()+ax.get_ygridlines())
        for p in (ax.xaxis.label,ax.yaxis.label):
            if p.get_text():assert p.get_fontsize()==46
        for p in ax.get_xticklabels()+ax.get_yticklabels():
            if p.get_visible():assert p.get_fontsize()==30
        if ax.get_legend():assert all(p.get_fontsize()==29 for p in ax.get_legend().get_texts())
        for line in ax.lines:
            if line.get_linestyle() not in ('None','none',''):assert line.get_linewidth()==4 and line.get_linestyle()=='-'
    p=OUT/f'figures/{name}.png';p.parent.mkdir(exist_ok=True);fig.savefig(p,dpi=100,bbox_inches='tight',pad_inches=.08);plt.close(fig)
    ITEMS.append(dict(path=str(p.relative_to(OUT)),sha256=sha(p),font='STIXGeneral',mathtext='cm',label_pt=46,tick_pt=30,legend_pt=29,
                      linewidth=4,unsmoothed=True,grid=False,**meta))

def targets():
    data={t:target_data(t)[0] for t in TARGETS};displays={t:display_psd(y) for t,y in data.items()}
    absolute=max(x[3] for x in displays.values());peak=max(float(abs(y).max()) for y in data.values())
    limits=[-70.,10.]
    for mode in ('absolute','own'):
        with context():
            fig,axes=plt.subplots(2,4,figsize=(64,25),sharex=True,sharey=True)
            for ax,t in zip(axes.ravel(),TARGETS):
                f,tt,p,ref=displays[t];mesh=ax.pcolormesh(tt,f/1000,relative_db(p,absolute if mode=='absolute' else ref),cmap='magma',shading='auto',vmin=limits[0],vmax=limits[1],rasterized=True)
                ax.set(xlabel='Time [s]',ylabel='Frequency [kHz]',xlim=(tt[0],tt[-1]),ylim=(0,10));label(ax,t)
            colorbar(fig,mesh,axes);save(fig,'targets_spectrogram_'+mode,color_limits=limits,reference='max8Target PSD' if mode=='absolute' else 'eachTarget PSD')
    with context():
        fig,axes=plt.subplots(2,4,figsize=(64,24),sharex=True,sharey=True)
        for ax,(t,y) in zip(axes.ravel(),data.items()):
            ax.plot(np.arange(10000)/50000,y/peak,color=COLORS[0]);ax.set(xlabel='Time [s]',ylabel='Pressure / shared peak',xlim=(0,.2));label(ax,t)
            wavfile.write(OUT/f'targets/{t}/Target_global_gain.wav',50000,(y/peak).astype(np.float32))
        save(fig,'targets_waveforms',shared_amplitude_reference=peak)
    write(OUT/'display_settings.json',dict(STFT='unchanged acoustic_views.display_psd',nperseg=245760,noverlap=184320,window='blackmanharris',
        resampling_rate=10000000,frequency_Hz=[0,10000],color_limits_db=limits,target_reference_psd={t:x[3] for t,x in displays.items()},
        target_global_reference_psd=absolute,target_global_wav_gain=1/peak,loss_normalization='eachTarget own peak; unchanged fromIssue22',
        comparison_wav_gain='eachTarget own peak shared by Target/Final/Selected; no output-specific normalization'))

def learning():
    curves={};steps=np.arange(0,4097,128)
    for t in TARGETS:
        for seed in SEEDS:
            p=folder(t,seed)/'curve.json.gz';curves[t,seed]=read(p) if p.exists() else []
    for metric in ('acoustic_error','log_spectral','envelope','weighted_loss'):
        with context():
            fig,axes=plt.subplots(2,4,figsize=(64,25),sharex=True,sharey=True)
            for ax,t in zip(axes.ravel(),TARGETS):
                mat=np.full((3,33),np.nan)
                for seed in SEEDS:
                    for r in curves[t,seed]:mat[seed,r['episodes']//128]=r[metric] if metric in ('acoustic_error','weighted_loss') else r['acoustic_components'][metric]
                mean,sd=mat.mean(0),mat.std(0,ddof=1)
                ax.plot(steps,mean,color=COLORS[0]);ax.fill_between(steps,mean-sd,mean+sd,color=COLORS[0],alpha=STD_ALPHA,linewidth=0)
                ax.set(xlabel='Training trials',ylabel={'acoustic_error':r'$E_{\rm total}$','log_spectral':r'$E_{\rm spec}$','envelope':r'$E_{\rm env}$','weighted_loss':r'$J$'}[metric],xlim=(0,4096));label(ax,t)
            save(fig,'learning_'+metric,observed_points=33,sd_ddof=1)
    with context():
        fig,axes=plt.subplots(2,4,figsize=(64,25),sharex=True,sharey=True)
        for ax,t in zip(axes.ravel(),TARGETS):
            for s in SEEDS:ax.plot([r['episodes'] for r in curves[t,s]],[r['acoustic_error'] for r in curves[t,s]],color=COLORS[s],label=f'seed {s}')
            ax.set(xlabel='Training trials',ylabel=r'$E_{\rm total}$',xlim=(0,4096));label(ax,t);ax.legend(loc='upper right')
        save(fig,'learning_all_seeds',observed_points=33)

def comparisons():
    settings=read(OUT/'display_settings.json');limits=settings['color_limits_db'];index=[]
    (OUT/'audio').mkdir(exist_ok=True)
    for t in TARGETS:
        target,_=target_data(t);peak=float(abs(target).max());ref=settings['target_reference_psd'][t]
        wavfile.write(OUT/f'audio/{t}_Target.wav',50000,(target/peak).astype(np.float32))
    for role in ('final','selected'):
        for group,ts in enumerate((list(TARGETS)[:4],list(TARGETS)[4:]),1):
            with context():
                fig,axes=plt.subplots(4,4,figsize=(64,38),sharex=True,sharey=True)
                for col,t in enumerate(ts):
                    target,_=target_data(t);peak=float(abs(target).max());ref=settings['target_reference_psd'][t]
                    for ri,s in enumerate((None,*SEEDS)):
                        w=target if s is None else np.load(folder(t,s)/f'{role}.npz')['audio']
                        f,tt,p,_=display_psd(w);mesh=axes[ri,col].pcolormesh(tt,f/1000,relative_db(p,ref),shading='auto',cmap='magma',vmin=limits[0],vmax=limits[1],rasterized=True)
                        ax=axes[ri,col];ax.set(xlim=(tt[0],tt[-1]),ylim=(0,10),ylabel='Frequency [kHz]' if col==0 else '');label(ax,f'{t} / Target' if s is None else f'{t} / {role} / s{s}')
                        if ri==3:ax.set_xlabel('Time [s]')
                        if s is not None:
                            p=folder(t,s)/f'{role}.npz';dest=OUT/f'audio/{t}_s{s}_{role}.wav';wavfile.write(dest,50000,(w/peak).astype(np.float32))
                            index.append(dict(target=t,seed=s,role=role,npz=str(p.relative_to(OUT)),wav=str(dest.relative_to(OUT)),gain=1/peak))
                colorbar(fig,mesh,axes);save(fig,f'spectrogram_{role}_group{group}',targets=ts,target_top=True,color_limits=limits,PSD='perTarget reference fixed acrossallseeds/roles')
    with context():
        fig,axes=plt.subplots(4,4,figsize=(64,40),sharex=True,sharey=True)
        for k,t in enumerate(TARGETS):
            target,_=target_data(t);peak=float(abs(target).max());row=(k//4)*2;col=k%4
            for rr,role in enumerate(('final','selected')):
                ax=axes[row+rr,col];ax.plot(np.arange(10000)/50000,rms_envelope(target,peak),color='#222222',label='Target')
                for s in SEEDS:
                    with np.load(folder(t,s)/f'{role}.npz') as z:w=z['audio']
                    ax.plot(np.arange(10000)/50000,rms_envelope(w,peak),color=COLORS[s],label=f'seed{s}')
                ax.set(xlabel='Time [s]',ylabel='RMS / Target peak',xlim=(0,.2));label(ax,f'{t} / {role}');ax.legend(loc='upper right')
        save(fig,'RMS_envelopes',all_samples=10000,window_ms=5,common_axes=True)
    with (OUT/'audio_index.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(index[0]));w.writeheader();w.writerows(index)

def map_features():
    with (OUT/'target_summary.csv').open() as f:stats=list(csv.DictReader(f))
    diag={r['target']:r for r in read(OUT/'targets/diagnostics.json')['targets']}
    with context():
        fig,ax=plt.subplots(figsize=(19,14));eps=np.array([TARGETS[r['target']][0]/1e6 for r in stats]);ps=np.array([TARGETS[r['target']][2]/1e6 for r in stats]);error=np.array([float(r['E_total_mean']) for r in stats])
        mesh=ax.scatter(eps,ps,c=error,cmap='viridis',s=500,edgecolors='black')
        for r,x,y in zip(stats,eps,ps):ax.annotate(r['target'],(x,y),xytext=(8,12),textcoords='offset points',fontsize=29)
        ax.set(xlabel=r'$\varepsilon_l$ [$10^6$ model units]',ylabel=r'$p_s$ [$10^6$ model units]',xlim=(25,50),ylim=(2.5,4.1))
        colorbar(fig,mesh,[ax],label=r'Final $E_{\rm total}$');save(fig,'MAP_8points_error',background_MAP=False,interpolation=False)
    with context():
        fig,axes=plt.subplots(1,2,figsize=(38,14),sharey=True)
        for ax,key,xlabel in zip(axes,['SE','f0_Hz'],['Spectral entropy (legacy definition)','AC fundamental estimate [Hz]']):
            for r in stats:
                x=diag[r['target']]['features'][key]
                if x is None:continue
                y=float(r['E_total_mean']);ax.errorbar(x,y,yerr=float(r['E_total_sample_sd']),fmt='o',linestyle='-',color=COLORS[0],capsize=6)
                ax.annotate(r['target'],(x,y),xytext=(7,8),textcoords='offset points',fontsize=29)
            ax.set(xlabel=xlabel,ylabel=r'Final $E_{\rm total}$')
        save(fig,'features_vs_error',exploratory_only=True,missing_F0_not_filled=True)

def parameters():
    with (OUT/'endpoints.csv').open() as f:data=list(csv.DictReader(f))
    with context():
        fig,axes=plt.subplots(3,2,figsize=(38,32),sharex=True,sharey='row')
        for col,role in enumerate(('final','selected')):
            for row,(key,label_text) in enumerate([('delta_epsilon_l',r'$\Delta\varepsilon_l$ [model units]'),('delta_ps',r'$\Delta p_s$ [model units]'),('delta_f0_l',r'$\Delta f_{0,l}$ [coefficient]')]):
                ax=axes[row,col]
                for i,t in enumerate(TARGETS):
                    values=[float(r[key]) for r in data if r['target']==t and r['role']==role]
                    for s,value in enumerate(values):ax.plot([i],[value],marker=['o','s','^'][s],color=COLORS[s],label=f'seed{s}' if i==0 else None)
                    if len(values)==3:ax.errorbar(i,np.mean(values),yerr=np.std(values,ddof=1),fmt='D',linestyle='-',color='#222222',capsize=6,label='mean/SD' if i==0 else None)
                ax.set(xticks=range(8),xticklabels=list(TARGETS),xlabel='Target',ylabel=label_text if col==0 else '')
                ax.axhline(0,color='#777777');label(ax,role)
                if row==0:ax.legend(loc='upper right')
        save(fig,'parameter_errors',signed_difference_from_true_controls=True,no_parameter_error_in_reward=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('targets','learning','comparisons','map','all'));a=p.parse_args()
    (OUT/'figures').mkdir(exist_ok=True)
    if a.stage=='targets':targets()
    else:
        if a.stage in ('learning','all'):learning()
        if a.stage in ('comparisons','all'):comparisons()
        if a.stage in ('map','all'):map_features();parameters()
    write(OUT/f'figures_{a.stage}.json',ITEMS)
