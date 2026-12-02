"""MTG aggregate figures from saved observations, without smoothing."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .plot_style import context,colorbar,STD_ALPHA
from .issue29_data import OUT,PRIOR,IDS,SEEDS,folder,read,write,sha,target_audio,EXPECTED_CONTROLS_AUDIT_ONLY
from .acoustic_views import display_psd,relative_db,rms_envelope

COLORS={'A1':'#0072B2','A2':'#D55E00','B1':'#009E73','B2':'#CC79A7'}
ITEMS=[]


def rows(name):
    return list(csv.DictReader((OUT/name).open()))


def save(fig,name,**extra):
    path=OUT/f'figures/{name}.png';path.parent.mkdir(exist_ok=True)
    fig.canvas.draw()
    for ax in fig.axes:
        assert not ax.get_title() and not any(l.get_visible() for l in ax.get_xgridlines()+ax.get_ygridlines())
        for label in (ax.xaxis.label,ax.yaxis.label):
            if label.get_text():assert label.get_fontsize()==46
        for tick in ax.get_xticklabels()+ax.get_yticklabels():
            if tick.get_visible():assert tick.get_fontsize()==30
        if ax.get_legend():assert all(t.get_fontsize()==29 for t in ax.get_legend().get_texts())
        for line in ax.lines:assert line.get_linestyle()=='-' and line.get_linewidth()==4
    fig.savefig(path,dpi=100,bbox_inches='tight',pad_inches=.08)
    ITEMS.append(dict(path=str(path.relative_to(OUT)),sha256=sha(path),label_pt=46,tick_pt=30,
                      legend_pt=29,line_width_pt=4,style='plot_style.context',
                      all_observations=True,smoothing=False,grid=False,**extra))
    plt.close(fig)


def learning():
    data=rows('checkpoint_endpoints.csv');x=np.arange(0,4097,512)
    matrices={}
    for c in IDS:
        for metric in ('E_spec','E_env','E_total','J'):
            y=np.full((3,9),np.nan)
            for s in SEEDS:
                for r in data:
                    if (r['condition'],int(r['seed']))==(c,s):y[s,int(r['checkpoint'])//512]=float(r[metric])
            matrices[c,metric]=y
    labels={'E_spec':r'$E_{\rm spec}$','E_env':r'$E_{\rm env}$','E_total':r'$E_{\rm total}$','J':r'$J$'}
    for metric in ('E_spec','E_env','J'):
        with context():
            fig,ax=plt.subplots(figsize=(20,13))
            for c in IDS:
                y=matrices[c,metric];mean=y.mean(0);sd=y.std(0,ddof=1)
                ax.plot(x,mean,color=COLORS[c],label=c)
                ax.fill_between(x,mean-sd,mean+sd,color=COLORS[c],alpha=STD_ALPHA,linewidth=0)
            ax.set(xlabel='Training actions',ylabel=labels[metric],xlim=(0,4096));ax.legend(loc='upper right')
            save(fig,'learning_'+metric,points_per_seed=9,sample_sd_ddof=1,endpoint='64-action midpoint rollout terminal')
    with context():
        fig,axes=plt.subplots(1,3,figsize=(54,13),sharex=True,sharey=True)
        for seed,ax in zip(SEEDS,axes):
            for c in IDS:ax.plot(x,matrices[c,'E_total'][seed],color=COLORS[c],label=c)
            ax.set(xlabel='Training actions',ylabel=r'$E_{\rm total}$' if seed==0 else '',xlim=(0,4096))
            ax.text(.03,.95,f'seed {seed}',transform=ax.transAxes,fontsize=29,va='top')
            ax.legend(loc='upper right')
        save(fig,'learning_E_total_by_seed',points_per_seed=9)
    # Old absolute-value policy evaluations are distinct 1-action experiments.
    from .issue26_data import curve_for
    with context():
        fig,ax=plt.subplots(figsize=(25,16))
        for c in IDS:
            y=matrices[c,'E_total'];mu=y.mean(0);sd=y.std(0,ddof=1)
            ax.plot(x,mu,color=COLORS[c],label=c+' / 64-action terminal')
            ax.fill_between(x,mu-sd,mu+sd,color=COLORS[c],alpha=.1,linewidth=0)
        for c,color,label in [('A','#555555','Absolute narrow / 1 action'),('B','#8C564B','Absolute wide / 1 action')]:
            curves=[curve_for(c,s) for s in SEEDS]
            y=np.array([[p['acoustic_error'] for p in curve] for curve in curves]);xx=[p['episodes'] for p in curves[0]]
            ax.plot(xx,y.mean(0),color=color,label=label)
            ax.fill_between(xx,y.mean(0)-y.std(0,ddof=1),y.mean(0)+y.std(0,ddof=1),color=color,alpha=.1,linewidth=0)
        ax.set(xlabel='Training actions',ylabel=r'$E_{\rm total}$',xlim=(0,4096));ax.legend(loc='upper right')
        ylim=ax.get_ylim();save(fig,'learning_absolute_reference',different_evaluation_protocols=True)
    # Keep the standalone main E_total figure on exactly the comparison limits.
    with context():
        fig,ax=plt.subplots(figsize=(20,13))
        for c in IDS:
            y=matrices[c,'E_total'];mu=y.mean(0);sd=y.std(0,ddof=1)
            ax.plot(x,mu,color=COLORS[c],label=c);ax.fill_between(x,mu-sd,mu+sd,color=COLORS[c],alpha=STD_ALPHA,linewidth=0)
        ax.set(xlabel='Training actions',ylabel=r'$E_{\rm total}$',xlim=(0,4096),ylim=ylim);ax.legend(loc='upper right')
        save(fig,'learning_E_total',points_per_seed=9,sample_sd_ddof=1,shared_ylim_with_absolute_reference=list(ylim))


def episode_figures():
    keys=['epsilon_l','ps','f0_l','E_total','J']
    labels=[r'$\varepsilon_l$ [model units]',r'$p_s$ [model units]',r'$f_{0,l}$ [coefficient]',r'$E_{\rm total}$',r'$J$']
    targets=EXPECTED_CONTROLS_AUDIT_ONLY[[0,2,3]]
    for seed in SEEDS:
        with context():
            fig,axes=plt.subplots(5,3,figsize=(54,42),sharex=True,sharey='row')
            for col,kind in enumerate(('low','mid','high')):
                for c in IDS:
                    path=folder(c,seed)/('evaluations/step_4096.json.gz' if kind=='mid' else f'evaluations/final_{kind}.json.gz')
                    if not path.exists():continue
                    pp=read(path);theta=np.array([p['theta'] for p in pp]);data=[theta[:,i] for i in range(3)]+[[p['E_total'] for p in pp],[p['J'] for p in pp]]
                    for ri,values in enumerate(data):axes[ri,col].plot(range(65),values,color=COLORS[c],label=c)
                for ri in range(5):
                    ax=axes[ri,col];ax.set(xlim=(0,64),ylabel=labels[ri] if col==0 else '')
                    if ri<3:ax.axhline(targets[ri],color='#222222',label='Target')
                    if ri==4:ax.set_xlabel('Episode action step')
                    if ri==0:ax.text(.03,.97,f'{kind} / seed {seed}',transform=ax.transAxes,fontsize=29,va='top');ax.legend(loc='upper right')
            save(fig,f'episode_all_initials_seed{seed}',initials=['low','mid','high'],points_per_trajectory=65)
        with context():
            fig,axes=plt.subplots(5,1,figsize=(20,42),sharex=True)
            for c in ('A2','B2'):
                path=folder(c,seed)/'evaluations/final_common.json.gz'
                if not path.exists():continue
                pp=read(path);theta=np.array([p['theta'] for p in pp]);data=[theta[:,i] for i in range(3)]+[[p['E_total'] for p in pp],[p['J'] for p in pp]]
                for ri,values in enumerate(data):axes[ri].plot(range(65),values,color=COLORS[c],label=c)
            for ri,ax in enumerate(axes):
                ax.set(xlim=(0,64),ylabel=labels[ri])
                if ri<3:ax.axhline(targets[ri],color='#222222',label='Target')
            axes[0].legend(loc='upper right');axes[-1].set_xlabel('Episode action step')
            save(fig,f'episode_common_start_seed{seed}',initial='restricted-range midpoint, wide-domain observations',points_per_trajectory=65)
    # Fixed representative, selected prospectively rather than by outcome.
    with context():
        fig,axes=plt.subplots(5,1,figsize=(20,42),sharex=True)
        for c in IDS:
            path=folder(c,1)/'evaluations/step_4096.json.gz'
            if not path.exists():continue
            pp=read(path);theta=np.array([p['theta'] for p in pp]);data=[theta[:,i] for i in range(3)]+[[p['E_total'] for p in pp],[p['J'] for p in pp]]
            for ri,values in enumerate(data):axes[ri].plot(range(65),values,color=COLORS[c],label=c)
        for ri,ax in enumerate(axes):
            ax.set(xlim=(0,64),ylabel=labels[ri])
            if ri<3:ax.axhline(targets[ri],color='#222222',label='Target')
        axes[0].legend(loc='upper right');axes[-1].set_xlabel('Episode action step')
        save(fig,'episode_representative_seed1_mid',representative_preregistered=True,points_per_trajectory=65)


def sounds():
    from scipy.io import wavfile
    target=target_audio();reference=display_psd(target)[3];peak=float(abs(target).max())
    old_display=read(PRIOR/'display_settings.json');limits=old_display['color_limits_db']
    assert reference==old_display['target_psd_reference'] and peak==old_display['target_peak']
    audio=OUT/'audio';audio.mkdir(exist_ok=True);wavfile.write(audio/'Target.wav',50000,(target/peak).astype(np.float32))
    data={};index=[]
    for c in IDS:
        for seed in SEEDS:
            path=folder(c,seed)
            if not (path/'summary.json').exists():continue
            s=read(path/'summary.json')
            for ck in s['checkpoints']:
                n=ck['step'];p=path/f'evaluations/step_{n:04d}.npz'
                with np.load(p) as z:w=z['audio'].copy()
                dest=audio/f'{c}_s{seed}_checkpoint{n:04d}.wav';wavfile.write(dest,50000,(w/peak).astype(np.float32))
                index.append(dict(condition=c,seed=seed,role='checkpoint_endpoint',checkpoint=n,npz=str(p.relative_to(OUT)),wav=str(dest.relative_to(OUT)),gain=1/peak))
                if n==4096:data[c,seed]=w
            for r in s['supplemental']:
                kind=r['initial_kind'];p=path/f'evaluations/final_{kind}.npz'
                with np.load(p) as z:w=z['audio']
                dest=audio/f'{c}_s{seed}_final_{kind}.wav';wavfile.write(dest,50000,(w/peak).astype(np.float32))
                index.append(dict(condition=c,seed=seed,role='final_'+kind,checkpoint=4096,npz=str(p.relative_to(OUT)),wav=str(dest.relative_to(OUT)),gain=1/peak))
            if s['status']=='complete':
                with np.load(path/'training_best.npz') as z:w=z['audio']
                dest=audio/f'{c}_s{seed}_training_best.wav';wavfile.write(dest,50000,(w/peak).astype(np.float32))
                index.append(dict(condition=c,seed=seed,role='training_best',checkpoint=s['training_best']['trial'],npz=str((path/'training_best.npz').relative_to(OUT)),wav=str(dest.relative_to(OUT)),gain=1/peak))
    from .issue29_analysis import csv_write
    csv_write(OUT/'audio_index.csv',index)
    with context():
        fig,axes=plt.subplots(5,3,figsize=(54,38),sharex=True,sharey=True)
        for col,seed in enumerate(SEEDS):
            for ri,c in enumerate(('Target',*IDS)):
                if c!='Target' and (c,seed) not in data:continue
                w=target if c=='Target' else data[c,seed]
                f,t,p,_=display_psd(w);mesh=axes[ri,col].pcolormesh(t,f/1000,relative_db(p,reference),shading='auto',cmap='magma',vmin=limits[0],vmax=limits[1],rasterized=True)
                ax=axes[ri,col];ax.set(xlim=(t[0],t[-1]),ylim=(0,10),ylabel='Frequency [kHz]' if col==0 else '')
                ax.text(.03,.95,f'{c} / seed {seed}',transform=ax.transAxes,fontsize=29,va='top',bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
                if ri==4:ax.set_xlabel('Time [s]')
        colorbar(fig,mesh,axes)
        save(fig,'final_spectrograms_all_seeds',target_first_row=True,reference_psd=reference,color_limits_db=limits,individual_normalization=False)
    bounds=max([float(abs(target/peak).max())]+[float(abs(w/peak).max()) for w in data.values()])*1.05
    with context():
        fig,axes=plt.subplots(2,3,figsize=(54,22),sharex=True,sharey='row')
        for col,seed in enumerate(SEEDS):
            for c in ('Target',*IDS):
                if c!='Target' and (c,seed) not in data:continue
                w=target if c=='Target' else data[c,seed];color='#222222' if c=='Target' else COLORS[c]
                axes[0,col].plot(np.arange(len(w))/50000,w/peak,color=color,label=c)
                axes[1,col].plot(np.arange(len(w))/50000,rms_envelope(w,peak),color=color,label=c)
            axes[0,col].set(ylim=(-bounds,bounds),ylabel='Pressure / Target peak' if col==0 else '')
            axes[1,col].set(xlabel='Time [s]',ylabel='RMS / Target peak' if col==0 else '',xlim=(0,.2))
            axes[0,col].legend(loc='upper right');axes[0,col].text(.03,.95,f'seed {seed}',transform=axes[0,col].transAxes,fontsize=29,va='top')
        save(fig,'final_waveform_envelope_all_seeds',same_time_and_amplitude_axes=True,common_gain=1/peak)
    write(OUT/'display_settings.json',dict(reference_psd=reference,color_limits_db=limits,
                                          common_wav_gain=1/peak,display_stft='unchanged acoustic_views.display_psd',
                                          colors=COLORS,representative_seed=1,initial_kind='mid',
                                          font='STIXGeneral',mathtext='cm',style_module_sha256=sha(ROOT_STYLE),
                                          label_pt=46,tick_pt=30,legend_pt=29,line_width=4))


ROOT_STYLE=Path(__file__).resolve().parent/'plot_style.py'


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('learning','episodes','sounds','all'))
    a=p.parse_args();(OUT/'figures').mkdir(exist_ok=True)
    if a.stage in ('learning','all'):learning()
    if a.stage in ('episodes','all'):episode_figures()
    if a.stage in ('sounds','all'):sounds()
    write(OUT/f'figures_{a.stage}.json',ITEMS)
