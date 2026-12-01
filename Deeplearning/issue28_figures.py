"""Issue28 aggregate figures from saved data; no model or learning calls."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .issue28_data import OUT,CONTROLS,METHODS,SEEDS,target_path,folder
from .issue28_analysis import load,read,summaries
from .issue17_artifacts import read_record
from .acoustic_views import display_psd,relative_db,rms_envelope
from .plot_style import context,COLORS,STD_ALPHA,colorbar
from .caseb_epsilon_figures import identify,save
from .caseb_epsilon_diagnostics import write_json


def render(destination):
    dest=Path(destination);dest.mkdir(parents=True,exist_ok=False)
    runs=summaries();assert len(runs)==18 and all(r['status']=='complete' for r in runs)
    target=load(target_path('C3'));target_peak=float(abs(target['audio']).max())
    data={(d,m,s,role):load(folder('C3',d,m,s)/f'{role}.npz')
          for d in (3,4) for m in METHODS for s in SEEDS for role in ('final','selected')}
    psd={key:display_psd(z['audio']) for key,z in data.items()};target_psd=display_psd(target['audio']);ref=target_psd[3]
    maximum=max(float(relative_db(v[2],ref).max()) for v in psd.values())
    limits=[-40.,max(0.,float(np.ceil(maximum/5)*5))]
    saturation={str(key):dict(maximum_db=float(relative_db(v[2],ref).max()),
        above_0_fraction=float(np.mean(relative_db(v[2],ref)>0)),
        above_color_max_fraction=float(np.mean(relative_db(v[2],ref)>limits[1])),
        below_color_min_fraction=float(np.mean(relative_db(v[2],ref)<limits[0]))) for key,v in psd.items()}
    curves={(r['dim'],r['method'],r['seed']):read_record(folder('C3',r['dim'],r['method'],r['seed'])/'curve.json') for r in runs}
    records=[]

    def figure(fig,name,description):
        vertices=[]
        for ax in fig.axes:
            for line in ax.lines:
                a=np.column_stack((np.asarray(line.get_xdata(),float),np.asarray(line.get_ydata(),float)))
                vertices.append(dict(points=len(a),sha256=hashlib.sha256(a.tobytes()).hexdigest()))
        save(fig,dest,name,description,records);records[-1]['line_vertices']=vertices

    def panel(ax,d,label):
        f,t,p,_=d
        mesh=ax.pcolormesh(t,f/1000,relative_db(p,ref),shading='auto',cmap='magma',vmin=limits[0],vmax=limits[1],rasterized=True)
        ax.set(xlim=(t[0],t[-1]),ylim=(0,10));ax.set_xticks([.05,.1,.15]);ax.set_yticks([0,5,10]);identify(ax,label)
        return mesh

    def legend_space(axes,fraction=.35):
        for ax in np.asarray(axes).ravel():
            lo,hi=ax.get_ylim();ax.set_ylim(lo,hi+(hi-lo)*fraction)

    with context():
        fig,axes=plt.subplots(1,3,figsize=(46,11))
        mesh=panel(axes[0],target_psd,'C3 / Target');axes[0].set(xlabel='Time [s]',ylabel='Frequency [kHz]')
        colorbar(fig,mesh,axes[0])
        time=np.arange(10000)/50000
        axes[1].plot(time,target['audio']/target_peak,color=COLORS['Target']);axes[1].set(xlim=(0,.2),xlabel='Time [s]',ylabel='Pressure / Target peak')
        f,_,p,_=target_psd;axes[2].plot(f/1000,relative_db(p.mean(1),ref),color=COLORS['Target'])
        axes[2].set(xlim=(0,10),ylim=(-80,5),xlabel='Frequency [kHz]',ylabel='Mean PSD [dB]')
        figure(fig,'target','Frozen C3 Target, unprocessed pressure and full-display-window mean PSD; control vector is documented in REPORT')

        for role in ('final','selected'):
            fig,axes=plt.subplots(4,6,figsize=(84,36),sharex=True,sharey=True)
            for col,(dim,seed) in enumerate((d,s) for d in (3,4) for s in SEEDS):
                mesh=panel(axes[0,col],target_psd,f'Target / {dim}D / s{seed}')
                for row,method in enumerate(METHODS,1):
                    mesh=panel(axes[row,col],psd[dim,method,seed,role],f'{method} / {dim}D / s{seed}')
                axes[-1,col].set_xlabel('Time [s]')
            for ax in axes[:,0]:ax.set_ylabel('Frequency [kHz]')
            colorbar(fig,mesh,axes)
            figure(fig,role+'_spectrograms','Rows Target/SAC/TD3/PPO; columns3D s0/1/2 and4D s0/1/2; same reference and color scale across both roles')

        fig,axes=plt.subplots(3,2,figsize=(34,28),sharex=True,sharey=True)
        for row,seed in enumerate(SEEDS):
            for col,dim in enumerate((3,4)):
                ax=axes[row,col]
                for method in METHODS:
                    c=curves[dim,method,seed];ax.plot([r['episodes'] for r in c],[r['acoustic_error'] for r in c],label=method,color=COLORS[method])
                identify(ax,f'{dim}D / s{seed}');ax.legend(loc='upper right');ax.set(xlim=(0,4096));ax.set_xticks([0,2048,4096])
                if col==0:ax.set_ylabel(r'$E_{total}$')
                if row==2:ax.set_xlabel('Training candidates')
        lo,hi=axes[0,0].get_ylim();axes[0,0].set_ylim(min(0,lo),hi+(hi-lo)*.4)
        figure(fig,'learning_curves_all_seeds','All33 independent evaluations of all18 runs; no smoothing, thinning or omitted vertices')

        fig,axes=plt.subplots(4,2,figsize=(34,37),sharex=True,sharey='row')
        for row,(key,label) in enumerate((('log_spectral',r'$E_{spec}$'),('envelope',r'$E_{env}$'),('total',r'$E_{total}$'),('J',r'$J$'))):
            for col,dim in enumerate((3,4)):
                ax=axes[row,col]
                for method in METHODS:
                    c=[curves[dim,method,s] for s in SEEDS];x=[r['episodes'] for r in c[0]]
                    y=np.array([[r['weighted_loss'] if key=='J' else r['acoustic_components'][key] for r in z] for z in c])
                    mean=y.mean(0);sd=y.std(0,ddof=1)
                    ax.plot(x,mean,color=COLORS[method],label=method)
                    ax.fill_between(x,mean-sd,mean+sd,color=COLORS[method],alpha=STD_ALPHA)
                identify(ax,f'{dim}D');ax.set(xlim=(0,4096));ax.set_xticks([0,2048,4096]);ax.legend(loc='upper right')
                if col==0:ax.set_ylabel(label)
                if row==3:ax.set_xlabel('Training candidates')
            lo,hi=axes[row,0].get_ylim();axes[row,0].set_ylim(min(lo,0),hi+(hi-lo)*.4)
        figure(fig,'learning_curves_mean_sd','All33 points for all four metrics; mean and sample SD ddof1; shared dimension axes per metric')

        fig,axes=plt.subplots(4,2,figsize=(34,36),sharex=True,sharey='row')
        for row,index in enumerate((0,1,2,3)):
            for col,dim in enumerate((3,4)):
                ax=axes[row,col]
                ax.scatter([0],[CONTROLS['C3'][index]],s=240,marker='*',color=COLORS['Target'],label='Target')
                for x,method in enumerate(METHODS,1):
                    v=np.array([data[dim,method,s,'final']['physical_controls'][0,index] for s in SEEDS])
                    for seed,offset in zip(SEEDS,(-.18,0,.18)):
                        ax.scatter([x+offset],[v[seed]],marker=('o','s','^')[seed],s=150,color=COLORS[method],label=f'seed {seed}' if x==1 else None)
                    ax.plot([x+.34]*2,[v.mean()-v.std(ddof=1),v.mean()+v.std(ddof=1)],color=COLORS[method])
                    ax.scatter([x+.34],[v.mean()],s=150,marker='D',color=COLORS[method],label='mean ± SD' if x==1 else None)
                identify(ax,f'{dim}D'+(' / fixed right' if row==1 and dim==3 else ''))
                ax.set_xticks([0,1,2,3],['Target','SAC','TD3','PPO']);ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0),useOffset=False)
                ax.yaxis.get_offset_text().set_fontsize(30)
                if col==0:ax.set_ylabel((r'$\varepsilon_l$',r'$\varepsilon_r$',r'$p_s$',r'$f_{0,l}$')[row])
                if row==0:ax.legend(loc='upper right')
            lo,hi=axes[row,0].get_ylim();axes[row,0].set_ylim(lo-(hi-lo)*.03,hi+(hi-lo)*.6)
        figure(fig,'final_controls','Every seed and mean/sample SD, same physical scales across dimensions;3D right epsilon is fixed, not learned')

        fig,axes=plt.subplots(3,2,figsize=(34,28),sharey='row');mask=time>=.195
        for col,dim in enumerate((3,4)):
            for method,z in [('Target',target)]+[(m,data[dim,m,1,'final']) for m in METHODS]:
                axes[0,col].plot(time,rms_envelope(z['audio'],target_peak),color=COLORS[method],label=method)
                axes[1,col].plot(time[mask],z['audio'][mask]/target_peak,color=COLORS[method],label=method)
                f,_,p,_=target_psd if method=='Target' else psd[dim,method,1,'final']
                axes[2,col].plot(f/1000,relative_db(p.mean(1),ref),color=COLORS[method],label=method)
            for row in range(3):identify(axes[row,col],f'{dim}D / s1');axes[row,col].legend(loc='upper right')
            axes[0,col].set(xlim=(0,.2),xlabel='Time [s]');axes[0,col].set_xticks([0,.1,.2])
            axes[1,col].set(xlim=(.195,.2),xlabel='Time [s]');axes[1,col].set_xticks([.195,.1975,.2])
            axes[2,col].set(xlim=(0,10),ylim=(-80,max(10,limits[1]+10)),xlabel='Frequency [kHz]');axes[2,col].set_xticks([0,5,10])
        for row,label in enumerate(('RMS / Target peak','Pressure / Target peak','Mean PSD [dB]')):axes[row,0].set_ylabel(label)
        for row in (0,1):
            lo,hi=axes[row,0].get_ylim();axes[row,0].set_ylim(lo,hi+(hi-lo)*.45)
        figure(fig,'final_waveform_mean_psd','Preregistered representative seed1, full RMS, late5ms raw waveform and mean PSD; no alignment or individual gains')

        internal={(dim,m):load(OUT/f'audit/C3_{dim}D_{m}_s1_final.npz') for dim in (3,4) for m in METHODS}
        t=np.arange(1,10001)/50000;mask=t>=.18
        fig,axes=plt.subplots(4,4,figsize=(56,36),sharex=True)
        for di,dim in enumerate((3,4)):
            for col,(method,z) in enumerate([('Target',target)]+[(m,internal[dim,m]) for m in METHODS]):
                for variable in (0,1):
                    ax=axes[di*2+variable,col]
                    ax.plot(t[mask],z['diagnostic_samples'][mask,variable],color='#0072B2',label='Left')
                    ax.plot(t[mask],z['diagnostic_samples'][mask,variable+2],color='#D55E00',label='Right')
                    identify(ax,f'{dim}D / {method}'+(' / s1' if method!='Target' else ''))
                    ax.legend(loc='upper right');ax.set(xlim=(.18,.2),xlabel='Time [s]');ax.set_xticks([.18,.19,.2])
                    if col==0:ax.set_ylabel('Displacement [cm]' if variable==0 else 'Velocity [cm/s]')
        for variable in (0,1):
            group=[axes[r,c] for r in (variable,variable+2) for c in range(4)]
            lo=min(ax.get_ylim()[0] for ax in group);hi=max(ax.get_ylim()[1] for ax in group)
            for ax in group:ax.set_ylim(lo,hi+(hi-lo)*.5)
        figure(fig,'final_labial_states','Late20ms displacement and velocity for Target and all methods, seed1; same state scales across dimensions and methods')

        fig,axes=plt.subplots(2,4,figsize=(56,21),sharex=True,sharey=True)
        for row,dim in enumerate((3,4)):
            for col,(method,z) in enumerate([('Target',target)]+[(m,internal[dim,m]) for m in METHODS]):
                ax=axes[row,col]
                for index,label,color in ((8,'Left output','#0072B2'),(9,'Right output','#D55E00'),(6,'Feedback','#009E73')):
                    ax.plot(t[mask],z['diagnostic_samples'][mask,index]/1e6,color=color,label=label)
                identify(ax,f'{dim}D / {method}'+(' / s1' if method!='Target' else ''));ax.legend(loc='upper right')
                ax.set(xlim=(.18,.2),xlabel='Time [s]');ax.set_xticks([.18,.19,.2])
        axes[0,0].set_ylabel(r'Pressure terms [$10^6$ model units]');axes[1,0].set_ylabel(r'Pressure terms [$10^6$ model units]')
        lo,hi=axes[0,0].get_ylim();axes[0,0].set_ylim(lo,hi+(hi-lo)*.5)
        figure(fig,'final_acoustic_terms','Unfiltered coupled left/right outputs and common feedback; representative seed1; same scales, algebraic decomposition')

    write_json(dest/'display_settings.json',dict(styles=['science','ieee','no-latex'],font_family=['serif'],font_serif=['STIXGeneral'],
        mathtext_fontset='cm',text_usetex=False,label_pt=46,tick_pt=30,legend_pt=29,colorbar_label_pt=46,colorbar_tick_pt=30,
        line_width_pt=4,dpi=120,individual_normalization=False,reference_target='Saved C3 full-band display maximum PSD',
        reference_psd=ref,requested_color_limits_db=[-40,0],actual_color_limits_db=limits,saturation=saturation,
        stft=dict(window='blackmanharris',nperseg=245760,noverlap=184320,window_s=.024576,overlap=.75,
                  display_sample_rate_Hz=10000000,frequency_limits_Hz=[0,10000],complete_windows_only=True,detrend='constant',scaling='density'),
        acoustic_loss_unchanged=True,representative_seed=1,all_curve_points=33,sample_sd_ddof=1,
        figure_dimension_reason='Expand aggregate inches to preserve46/30/29pt; no reduced font size',figures=records))
    print(json.dumps(dict(figures=len(records),destination=str(dest),reference_psd=ref,color_limits=limits)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    render(parser.parse_args().output)
