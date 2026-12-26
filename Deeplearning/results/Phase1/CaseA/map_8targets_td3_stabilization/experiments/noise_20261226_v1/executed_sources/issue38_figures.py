"""Final-only figure set. Read old spectra by reference."""
import os
from .issue38_analysis import *
from .issue36_figures import (plt,Image,context,colorbar,STD_ALPHA,validate_canvas,verify_panels,
                              relative_db,BASE,STEPS,ERROR_LABELS)
from .issue31_data import OUT as DEPTH
from tempfile import TemporaryDirectory

FIG=OUT/'figures'
LABELS=dict(SAC0='SAC (initial)',SAC='SAC',A='TD3 A',B='TD3 B',C='TD3 C',D='TD3 D')
COLORS=dict(SAC0='#696969',SAC='#D55E00',A='#CC79A7',B='#0072B2',C='#009E73',D='#7B35A5')

def save(fig, stage, name, kind, **metadata):
    dpi = 120 if kind == 'spectrogram' else 100
    fig.set_dpi(dpi)
    audit = validate_canvas(fig)
    path = stage / f'{name}.png'
    fig.savefig(path, dpi=dpi, format='png')
    plt.close(fig)
    with Image.open(path) as im:
        im.verify()
    return dict(path=str((FIG / path.name).relative_to(ROOT)), sha256=sha(path),
                kind=kind, **audit, **metadata)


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
        return save(fig,stage,f'{t}_{c}_{role}_spectrogram','spectrogram',target=t,condition=c,role=role,
            input_files=refs,seed_errors=errors,time_limits_s=times[[0,-1]].tolist(),target_reference_PSD=reference,
            axis_label_pt=46,tick_pt=46,db_limits=limits,time_shift_s=0,STFT_unchanged=True)



def reference(c,t):
    if c=='SAC0':
        return next((DEPTH/'figures').glob(f'*/{t}_depth2_final_spectrogram_2x2.png'))
    if c=='SAC':return OLD/'figures'/f'{t}_E2_final_spectrogram.png'
    return PRIOR/'figures'/f'{t}_TD3_final_spectrogram.png'


def plot(rows):
    FIG.mkdir(exist_ok=True)
    index=['# Final 比較','', 'SAC (initial) は #30（#31 depth2表示）、SAC は #34 E2、TD3 B は #36。既存図は相対参照。','',
           '|Target|学習|'+'|'.join(LABELS.values())+'|','|---'*8+'|']
    files=[]
    lookup={(r['condition'],r['target'],r['seed'],r['trial']):r for r in rows}
    def lines(ax,metric,target=None):
        for c in METHODS:
            if target:
                x=STEPS
                arr=np.array([[lookup[c,target,s,i][metric] for i in x] for s in SEEDS])
            else:
                x=np.arange(8)
                arr=np.array([[lookup[c,t,s,4096][metric] for t in TARGETS] for s in SEEDS])
            mu,sd=arr.mean(0),arr.std(0,ddof=1)
            ax.plot(x,mu,label=LABELS[c],color=COLORS[c])
            ax.fill_between(x,mu-sd,mu+sd,color=COLORS[c],alpha=STD_ALPHA,linewidth=0)
        ax.legend(ncol=2)
    with TemporaryDirectory(dir=FIG) as d:
        stage=Path(d)
        for t in TARGETS:
            with context():
                fig,ax=plt.subplots(figsize=(22,16))
                lines(ax,'E_total',t)
                ax.set(xlabel='Training trials',ylabel=ERROR_LABELS[0],xlim=(0,4096),xticks=STEPS[::8])
                files.append(save(fig,stage,f'{t}_learning','learning',points=33))
            links=[t,f'[学習]({t}_learning.png)']
            for c in METHODS:
                if c in NEW:
                    rec=spectrogram(t,c,'final',stage)
                    path=ROOT/rec['path']
                else:
                    path=reference(c,t)
                    rec=dict(path=str(path.relative_to(ROOT)),sha256=sha(path),reused=True)
                files.append(rec)
                links.append(f'[{LABELS[c]}]({os.path.relpath(path,FIG)})')
            index.append('|'+'|'.join(links)+'|')
        with context():
            fig,axes=plt.subplots(1,3,figsize=(60,19))
            for ax,k,label in zip(axes,('E_total','E_spec','E_env'),ERROR_LABELS):
                lines(ax,k)
                ax.set(xlabel='Target',ylabel=label,xticks=range(8),xticklabels=list(TARGETS))
            files.append(save(fig,stage,'final_errors','errors'))
        assert len(list(stage.glob('*.png')))==33
        for p in stage.glob('*.png'):
            dest=FIG/p.name
            if dest.exists():assert sha(dest)==sha(p)
            else:p.replace(dest)
    assert len(files)==57 and all(sha(ROOT/r['path'])==r['sha256'] for r in files)
    write(FIG/'manifest.json',files)
    (FIG/'README.md').write_text('\n'.join(index+['','[Final 誤差](final_errors.png)'])+'\n')
