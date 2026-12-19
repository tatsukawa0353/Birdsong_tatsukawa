"""Research figures from retained data; no training and no physical integration."""
import hashlib
import io
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from .plot_style import context, colorbar, STD_ALPHA
from .acoustic_views import display_psd, relative_db
from .issue31_figures import validate_canvas
from .issue31_spectrograms import verify_panels
from .issue32_data import ROOT, OUT, BASE, PREVIOUS, WARMUPS, TARGETS, SEEDS, HORIZONS, folder, read, write, sha, target_path
from .issue32_analysis import csv_read

FIG=OUT/'figures'
COLORS={16:'#0072B2',256:'#D55E00',1024:'#009E73'}
MARKERS=('o','s','^')
LABELS={'E_total':r'$E_{\rm total}$','E_spec':r'$E_{\rm spec}$','E_env':r'$E_{\rm env}$','J':r'$J$'}
MANIFEST=None


def save(fig,name,**metadata):
    global MANIFEST
    if MANIFEST is None:
        MANIFEST=read(FIG/'manifest.json') if (FIG/'manifest.json').exists() else dict(images=[],native_sounds=0)
    dpi=120 if metadata.get('kind')=='spectrogram' else 100
    fig.set_dpi(dpi)
    audit=validate_canvas(fig)
    buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=dpi);plt.close(fig)
    data=buffer.getvalue();digest=hashlib.sha256(data).hexdigest();path=FIG/(name+'.png')
    existing=next((r for r in MANIFEST['images'] if r['file']==path.name),None)
    if existing:
        assert existing['sha256']==digest,'Saved figure differs; use a new output directory'
    if path.exists():
        assert sha(path)==digest
    else:
        temporary=path.with_name(path.name+f'.tmp-{os.getpid()}');temporary.write_bytes(data);os.replace(temporary,path)
    if not existing:
        MANIFEST['images'].append(dict(file=path.name,sha256=digest,dpi=dpi,source_sha256=sha(ROOT/'issue32_figures.py'),**audit,**metadata))
        write(FIG/'manifest.json',MANIFEST)
    print(path.name,flush=True)


def tag(ax,text):
    ax.text(.98,.98,text,transform=ax.transAxes,ha='right',va='top',fontsize=30)


def spectrograms():
    settings=read(BASE/'display_settings.json');limits=settings['color_limits_db']
    for t in TARGETS:
        with np.load(target_path(t)) as z:target=z['audio']
        frequency,times,psd,reference=display_psd(target)
        assert reference==settings['target_reference_psd'][t]
        for w in WARMUPS:
            for role in ('final','selected'):
                errors=[];inputs=[dict(path=str(target_path(t).relative_to(ROOT)),sha256=sha(target_path(t)))]
                with context(),plt.rc_context({'xtick.labelsize':46,'ytick.labelsize':46}):
                    fig,axes=plt.subplots(2,2,figsize=(28,26),sharex=False,sharey=False)
                    for ax,seed in zip(axes.ravel(),(None,*SEEDS)):
                        if seed is None:
                            power=psd;label='Target'
                        else:
                            point=folder(w,t,seed)/'points/step_16384'
                            raw=point/f'{role}.npz'
                            with np.load(raw) as z:f,tt,power,_=display_psd(z['audio'])
                            np.testing.assert_array_equal(times,tt);np.testing.assert_array_equal(frequency,f)
                            e=read(point/'metrics.json')[role]['acoustic_error']
                            label=f'Seed {seed}  |  '+r'$E_{\rm total}$'+f' = {e:.6f}'
                            errors.append(dict(seed=seed,E_total=e))
                            inputs.extend(dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in (raw,point/'metrics.json'))
                        mesh=ax.pcolormesh(times,frequency/1000,relative_db(power,reference),shading='gouraud',
                            cmap='magma',vmin=limits[0],vmax=limits[1],rasterized=True)
                        ax.set(xlabel='Time [s]',ylabel='Frequency [kHz]',xlim=(times[0],times[-1]),ylim=(0,10),
                            xticks=[.04,.08,.12,.16],yticks=[0,2,4,6,8,10])
                        ax.set_xticklabels(['0.04','0.08','0.12','0.16'])
                        ax.tick_params(labelsize=46,labelbottom=True,labelleft=True)
                        ax.set_title(label,loc='left',fontsize=30,pad=20)
                    bar=colorbar(fig,mesh,axes);bar.set_label('Relative PSD [dB]',fontsize=46,labelpad=28);bar.ax.tick_params(labelsize=46)
                    fig.canvas.draw();verify_panels(fig,axes,times,limits)
                    save(fig,f'{t}_warmup{w}_step16384_{role}_spectrogram_2x2',kind='spectrogram',target=t,warmup=w,role=role,
                        horizon=16384,input_files=inputs,seed_errors=errors,time_limits_s=[float(times[0]),float(times[-1])],
                        frequency_kHz=[0,10],target_reference_PSD=reference,db_limits=limits,cmap='magma',
                        axis_label_pt=46,tick_pt=46,all_panel_labels_ticks=True,no_horizontal_margin=True,
                        STFT_unchanged=True,time_shift_s=0,error_recalculations=0)


def learning():
    steps=np.arange(0,16385,128)
    for t in TARGETS:
        data={(w,s):read(folder(w,t,s)/'curve.json.gz') for w in WARMUPS for s in SEEDS}
        with context():
            fig,axes=plt.subplots(2,3,figsize=(54,30))
            for ax,metric in zip([axes[0,0],axes[0,1],axes[0,2],axes[1,0]],('E_total','E_spec','E_env','J')):
                for w in WARMUPS:
                    mat=np.array([[r['acoustic_error'] if metric=='E_total' else r['weighted_loss'] if metric=='J'
                        else r['acoustic_components']['log_spectral' if metric=='E_spec' else 'envelope'] for r in data[w,s]] for s in SEEDS])
                    mean,sd=mat.mean(0),mat.std(0,ddof=1)
                    ax.plot(steps,mean,color=COLORS[w],label=f'warmup {w}')
                    ax.fill_between(steps,mean-sd,mean+sd,color=COLORS[w],alpha=STD_ALPHA,linewidth=0)
                ax.set(xlabel='Training trials',ylabel=LABELS[metric],xlim=(0,16384),xticks=[0,4096,8192,12288,16384])
                ax.legend(loc='upper right')
            for ax,key,label in ((axes[1,1],'acoustic_error',LABELS['E_total']),(axes[1,2],'weighted_loss',LABELS['J'])):
                for w in WARMUPS:
                    for s in SEEDS:
                        ax.plot(steps,[r[key] for r in data[w,s]],color=COLORS[w],marker=MARKERS[s],markersize=4)
                ax.set(xlabel='Training trials',ylabel=label,xlim=(0,16384),xticks=[0,4096,8192,12288,16384])
                tag(ax,'Individual seeds')
            handles=[Line2D([],[],color=COLORS[w],label=f'warmup {w}') for w in WARMUPS]
            handles.extend(Line2D([],[],color='#555555',marker=MARKERS[s],linestyle='None',label=f'seed{s}') for s in SEEDS)
            fig.legend(handles=handles,loc='outside lower center',ncol=6,frameon=False)
            save(fig,f'{t}_learning_warmups',kind='learning',target=t,observed_points=129,sample_sd_ddof=1,
                 individual_seeds=True,smoothed=False,subsampled=False,xlim=[0,16384])


def endpoints_and_controls():
    data=csv_read(OUT/'endpoints.csv');x=np.arange(8)
    for role in ('final','selected'):
        with context():
            fig,axes=plt.subplots(3,4,figsize=(64,42),sharey='col')
            for ri,h in enumerate(HORIZONS):
                for ax,key in zip(axes[ri],('E_total','E_spec','E_env','J')):
                    for w in WARMUPS:
                        mat=np.array([[float(next(r[key] for r in data if (r['warmup'],r['horizon'],r['target'],r['seed'],r['role'])==(str(w),str(h),t,str(s),role))) for t in TARGETS] for s in SEEDS])
                        mean,sd=mat.mean(0),mat.std(0,ddof=1)
                        ax.plot(x,mean,color=COLORS[w],label=f'warmup {w}')
                        ax.fill_between(x,mean-sd,mean+sd,color=COLORS[w],alpha=STD_ALPHA,linewidth=0)
                        for s in SEEDS:ax.scatter(x+(s-1)*.07,mat[s],marker=MARKERS[s],color=COLORS[w],s=100)
                    ax.set(xlabel='Target',ylabel=LABELS[key],xticks=x,xticklabels=list(TARGETS));tag(ax,f'{h} trials')
                    if ri==0:ax.legend(loc='upper left')
            save(fig,f'{role}_errors_horizons',kind='endpoint_errors',role=role,horizons=list(HORIZONS),sample_sd_ddof=1)
        with context():
            fig,axes=plt.subplots(3,3,figsize=(52,42),sharey='col')
            for ri,h in enumerate(HORIZONS):
                for col,(key,scale,label,index) in enumerate((('epsilon_l',1e6,r'$\varepsilon_l$ [$10^6$ model units]',0),
                    ('ps',1e6,r'$p_s$ [$10^6$ model units]',2),('f0_l',1e3,r'$f_{0,l}$ [$10^3$ coefficient]',3))):
                    ax=axes[ri,col];ax.plot(x,[c[index]/scale for c in TARGETS.values()],color='#222222',label='Target')
                    for w in WARMUPS:
                        mat=np.array([[float(next(r[key] for r in data if (r['warmup'],r['horizon'],r['target'],r['seed'],r['role'])==(str(w),str(h),t,str(s),role)))/scale for t in TARGETS] for s in SEEDS])
                        mean,sd=mat.mean(0),mat.std(0,ddof=1);ax.plot(x,mean,color=COLORS[w],label=f'warmup {w}')
                        ax.fill_between(x,mean-sd,mean+sd,color=COLORS[w],alpha=STD_ALPHA,linewidth=0)
                        for s in SEEDS:ax.scatter(x+(s-1)*.07,mat[s],marker=MARKERS[s],color=COLORS[w],s=100)
                    ax.set(xlabel='Target',ylabel=label,xticks=x,xticklabels=list(TARGETS));tag(ax,f'{h} trials')
                    if ri==0:ax.legend(loc='upper left')
            save(fig,f'{role}_physical_controls',kind='controls',role=role,horizons=list(HORIZONS),f0_is_coefficient=True)


def acoustic_features():
    rows=[r for r in csv_read(OUT/'acoustic_features.csv') if r['role']=='Target' or r['horizon']=='16384']
    metrics=(('f0_Hz','F0 estimate [Hz]'),('SE','Spectral entropy'),('legacy_HNR_dB','HNR [dB]'),('SCI','SCI'))
    def valid(r,k):return r[k]!='' and not(k=='SE' and r['SE_zero_gate_flag']=='True')
    limits={}
    for k,_ in metrics:
        vals=[float(r[k]) for r in rows if valid(r,k)];span=max(np.ptp(vals),.1)
        limits[k]=(min(vals)-.2*span,max(vals)+.1*span)
    for role in ('final','selected'):
        with context():
            fig,axes=plt.subplots(8,4,figsize=(64,76),sharey='col')
            for ri,t in enumerate(TARGETS):
                target=next(r for r in rows if r['target']==t and r['role']=='Target')
                for ci,(k,label) in enumerate(metrics):
                    ax=axes[ri,ci]
                    if valid(target,k):ax.plot([0],[float(target[k])],marker='D',color='#222222',markersize=11)
                    else:ax.text(0,.04,'NA',transform=ax.get_xaxis_transform(),ha='center',fontsize=29)
                    for pos,w in enumerate(WARMUPS,1):
                        group=[next(r for r in rows if (r['target'],r['warmup'],r['role'],r['seed'])==(t,str(w),role,str(s))) for s in SEEDS]
                        absent=[]
                        for s,r in enumerate(group):
                            if not valid(r,k):absent.append(str(s));continue
                            ax.plot([pos+(s-1)*.17],[float(r[k])],marker=MARKERS[s],color=COLORS[w],markersize=10)
                        if absent:ax.text(pos,.04,'NA: '+','.join(absent),transform=ax.get_xaxis_transform(),ha='center',fontsize=29)
                        vals=[float(r[k]) for r in group if valid(r,k)]
                        if len(vals)==3:ax.errorbar(pos,np.mean(vals),yerr=np.std(vals,ddof=1),fmt='D',color=COLORS[w],capsize=6,linestyle='-')
                        if k=='SE' and any(r['SE_zero_gate_flag']=='True' for r in group):
                            ax.text(pos,.12,'0*',transform=ax.get_xaxis_transform(),ha='center',fontsize=29)
                    ax.set(xlabel='Initial random trials',ylabel=label,xticks=[0,1,2,3],xticklabels=['Target','16','256','1024'],
                        xlim=(-.45,3.5),ylim=limits[k]);tag(ax,t)
            handles=[Line2D([],[],marker=MARKERS[s],color='#555555',linestyle='None',label=f'seed{s}') for s in SEEDS]
            fig.legend(handles=handles,loc='outside lower center',ncol=3,frameon=False)
            save(fig,f'{role}_acoustic_features_16384',kind='legacy_features',role=role,horizon=16384,
                 NA_explicit=True,SE_zero_gate_as_NA=True,shared_limits=limits)


def maps():
    grid=read(OUT/'diagnostics/grid.json');rows=csv_read(OUT/'diagnostics/map.csv')
    for region in ('coarse','fine'):
        es=grid[region+'_e'];ps=grid[region+'_p']
        for metrics,stem in ((('E_total','J'),'errors'),(('E_spec','E_env'),'components')):
            maxima={k:max(float(r[k]) for r in rows if r['failed']=='False') for k in metrics}
            with context():
                fig,axes=plt.subplots(3,2,figsize=(40,40),sharex=True,sharey=True)
                for col,k in enumerate(metrics):
                    for ri,f0 in enumerate(grid['slices']):
                        ax=axes[ri,col];data={(float(r['epsilon_l']),float(r['ps'])):r for r in rows if float(r['f0_l'])==f0}
                        z=np.array([[float(data[e,p][k]) for e in es] for p in ps])
                        mask=np.array([[data[e,p]['failed']=='True' for e in es] for p in ps])
                        mesh=ax.pcolormesh(np.array(es)/1e6,np.array(ps)/1e6,np.ma.masked_where(mask,np.maximum(z,.001)),
                            shading='nearest',cmap='viridis',norm=LogNorm(vmin=.001,vmax=max(maxima[k],.002)),rasterized=True)
                        ax.set(xlabel=r'$\varepsilon_l$ [$10^6$ model units]',ylabel=r'$p_s$ [$10^6$ model units]',
                            xlim=(es[0]/1e6,es[-1]/1e6),ylim=(ps[0]/1e6,ps[-1]/1e6));tag(ax,f'$f_{{0,l}}$ = {f0:g}')
                        if f0==49000:ax.plot([26],[2.6],marker='*',color='#D55E00',markersize=20)
                    colorbar(fig,mesh,axes[:,col],label=LABELS[k])
                save(fig,f'T1_{region}_MAP_{stem}',kind='diagnostic_MAP',region=region,metrics=list(metrics),
                     shared_norm_max=maxima,display_positive_floor=.001,zero_error_below_display_floor=True,
                     interpolated=False,numerical_failure_masked=True)
        with context():
            fig,axes=plt.subplots(1,3,figsize=(48,15),sharey=True)
            for ax,f0 in zip(axes,grid['slices']):
                data={(float(r['epsilon_l']),float(r['ps'])):r for r in rows if float(r['f0_l'])==f0}
                z=np.array([[2 if data[e,p]['failed']=='True' else int(data[e,p]['sustained']=='True') for e in es] for p in ps])
                mesh=ax.pcolormesh(np.array(es)/1e6,np.array(ps)/1e6,z,shading='nearest',
                    cmap=ListedColormap(['#eeeeee','#0072B2','#CC79A7']),norm=BoundaryNorm([-.5,.5,1.5,2.5],3),rasterized=True)
                ax.set(xlabel=r'$\varepsilon_l$ [$10^6$ model units]',ylabel=r'$p_s$ [$10^6$ model units]',
                    xlim=(es[0]/1e6,es[-1]/1e6),ylim=(ps[0]/1e6,ps[-1]/1e6));tag(ax,f'$f_{{0,l}}$ = {f0:g}')
            bar=colorbar(fig,mesh,axes,label='Voicing proxy class');bar.set_ticks([0,1,2],labels=['Non-sustained','Sustained','Numerical failure'])
            save(fig,f'T1_{region}_MAP_voicing',kind='diagnostic_voicing',region=region,interpolated=False)
    with context():
        fig,axes=plt.subplots(1,2,figsize=(40,15))
        for ax,k in zip(axes,('E_total','J')):
            for (e,p),color in zip(((26000000.,2600000.),(25500000.,2600000.),(26000000.,2550000.)),COLORS.values()):
                data=sorted((r for r in rows if float(r['epsilon_l'])==e and float(r['ps'])==p and 'f0_sensitivity' in r['groups']),key=lambda r:float(r['f0_l']))
                ax.plot([float(r['f0_l'])-49000 for r in data],[float(r[k]) for r in data],color=color,marker='o',label=f'{e/1e6:g}M, {p/1e6:g}M')
            ax.set_xscale('symlog',linthresh=50);ax.set(xlabel=r'$f_{0,l}-49000$ [coefficient]',ylabel=LABELS[k]);ax.legend(loc='upper left')
        save(fig,'T1_lower_f0_sensitivity',kind='f0_sensitivity',fixed_epsilon_ps_before_inspection=True,
             all_sensitivity_points_in_CSV=True,interpolated=False)


def exploration(historical=False):
    groups=(2,3,4) if historical else WARMUPS
    data={}
    for g in groups:
        traces=[]
        for s in SEEDS:
            path=(BASE/f'runs/T1/seed_{s}' if g==2 else PREVIOUS/f'runs/depth_{g}/T1/seed_{s}') if historical else folder(g,'T1',s)
            traces.extend(read(path/'training_trace.json.gz'))
        warmup=16 if historical else g
        data[g]=[[r for r in traces if r['episodes']<=warmup],[r for r in traces if r['episodes']>warmup]]
    with context():
        fig,axes=plt.subplots(3,3,figsize=(54,42))
        for col,g in enumerate(groups):
            for row in (0,1):
                entries=data[g][row];c=np.array([r['physical_controls'] for r in entries]);voiced=np.array([r['sustained_voiced'] for r in entries])
                hist,xe,ye=np.histogram2d(c[:,0]/1e6,c[:,2]/1e6,bins=[np.linspace(25,50,51),np.linspace(2.5,4,51)])
                hist/=len(entries)
                ax=axes[row,col];mesh=ax.pcolormesh(xe,ye,np.ma.masked_where(hist.T==0,hist.T),norm=LogNorm(vmin=1e-5,vmax=1),cmap='Greys',shading='flat')
                ax.scatter(c[voiced,0]/1e6,c[voiced,2]/1e6,s=14,color='#D55E00',alpha=.55)
                ax.set(xlabel=r'$\varepsilon_l$ [$10^6$ model units]',ylabel=r'$p_s$ [$10^6$ model units]',xlim=(25,50),ylim=(2.5,4))
                tag(ax,f'{g} layers' if historical else f'warmup {g}')
                ax.text(.02,.03,f'{"Random" if row==0 else "Learned"}: {voiced.sum()}/{len(entries)} sustained',transform=ax.transAxes,fontsize=29)
            ax=axes[2,col]
            for row,color in ((0,'#0072B2'),(1,'#D55E00')):
                entries=data[g][row];values=np.array([r['physical_controls'][3] for r in entries]);voice=np.array([r['sustained_voiced'] for r in entries])
                bins=np.linspace(49000,800000,61);counts,_=np.histogram(values,bins=bins);vcounts,_=np.histogram(values[voice],bins=bins)
                centers=(bins[:-1]+bins[1:])/2000
                ax.plot(centers,np.where(counts>0,counts/len(entries),np.nan),color=color,label='Random' if row==0 else 'Learned')
                ax.plot(centers,np.where(vcounts>0,vcounts/len(entries),np.nan),color=('#009E73' if row==0 else '#CC79A7'),label='Random sustained' if row==0 else 'Learned sustained')
            ax.set_yscale('log');ax.set(xlabel=r'$f_{0,l}$ [$10^3$ coefficient]',ylabel='Probability / bin',xlim=(49,800));ax.legend(loc='upper left')
        colorbar(fig,mesh,axes[:2,:],label='Candidate probability / cell')
        save(fig,'historical_T1_exploration' if historical else 'T1_warmup_exploration',kind='exploration',historical=historical,
             projection='epsilon_l/ps projection of all f0_l49k..800k; not a fixed-f0 MAP slice',
             sustained_points_all_shown=True,groups=list(groups),zero_histogram_counts_masked=True)


def entropy():
    steps=np.arange(0,16385,128)
    with context():
        fig,axes=plt.subplots(2,2,figsize=(36,27))
        for ax,index,label in zip(axes.ravel(),(-1,0,1,2),('Entropy coefficient',r'Action SD: $\varepsilon_l$',r'Action SD: $p_s$',r'Action SD: $f_{0,l}$')):
            for w in WARMUPS:
                mat=np.array([[r['policy_statistics']['alpha'] if index==-1 else r['policy_statistics']['normalized_action_std_mc'][index]
                    for r in read(folder(w,'T1',s)/'curve.json.gz')] for s in SEEDS])
                mean,sd=mat.mean(0),mat.std(0,ddof=1);ax.plot(steps,mean,color=COLORS[w],label=f'warmup {w}')
                ax.fill_between(steps,mean-sd,mean+sd,color=COLORS[w],alpha=STD_ALPHA,linewidth=0)
            ax.set(xlabel='Training trials',ylabel=label,xlim=(0,16384),xticks=[0,4096,8192,12288,16384]);ax.legend(loc='upper right')
        save(fig,'T1_entropy_action_dispersion',kind='policy_statistics',observed_points=129,smoothed=False,subsampled=False)


def all_figures():
    FIG.mkdir(parents=True,exist_ok=True)
    spectrograms();learning();endpoints_and_controls();acoustic_features();maps();exploration(True);exploration(False);entropy()
    index_figures()


def index_figures():
    manifest=read(FIG/'manifest.json')
    specs=[r for r in manifest['images'] if r['kind']=='spectrogram']
    assert len(specs)==48
    lines=['# MAP8・warmup/予算比較の図索引','','16384試行のFinalとSelectedを別ファイルに保存。全小図の軸/目盛46pt・実STFT時刻・共通Target PSD。','',
        '| Target | w16 Final | w16 Selected | w256 Final | w256 Selected | w1024 Final | w1024 Selected |','|---|---|---|---|---|---|---|']
    for t in TARGETS:
        cells=[t]
        for w in WARMUPS:
            for role in ('final','selected'):
                r=next(r for r in specs if (r['target'],r['warmup'],r['role'])==(t,w,role));cells.append(f'[{role}]({r["file"]})')
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','集約比較・診断：','']
    lines.extend(f'- [{r["file"]}]({r["file"]})' for r in manifest['images'] if r['kind']!='spectrogram')
    lines+=['','MAPは測定点の色セル。発声の補間判定なし。探索図は全f0を投影した分布で固定f0断面とは異なる。',
        '特徴量図のNAは未評価、0*は旧SE gate戻り値で真のentropy0を意味しない。','[画像hash・機械検査](manifest.json)。']
    (FIG/'README.md').write_text('\n'.join(lines)+'\n')
