"""Aggregate plots from saved data only; refuses existing destination.

python -m Deeplearning.caseb_epsilon_figures --output /tmp/epsilon-redraw
"""
import argparse
import json
from pathlib import Path
import hashlib

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

from .caseb_epsilon_diagnostics import OUT, CASES, OLD_T3, load, sha, write_json
from .acoustic_views import display_psd, relative_db
from .plot_style import context, colorbar

COLORS = {'Left': '#0072B2', 'Right': '#D55E00', 'Feedback': '#009E73', 'Old T3': '#555555'}


def identify(ax, text):
    ax.text(.025, .96, text, transform=ax.transAxes, ha='left', va='top', fontsize=29,
            bbox=dict(facecolor='white', alpha=.88, edgecolor='none', pad=3))


def save(fig, dest, name, description, records):
    fig.canvas.draw()
    fonts, widths = set(), set()
    for ax in fig.axes:
        assert not ax.get_title()
        assert not any(t.get_visible() for t in ax.get_xgridlines()+ax.get_ygridlines())
        for label in (ax.xaxis.label, ax.yaxis.label):
            if label.get_text():
                assert label.get_fontsize() == 46
                fonts.add(fm.FontProperties(fname=fm.findfont(label.get_fontproperties())).get_name())
        assert all(t.get_fontsize() == 30 for t in ax.get_xticklabels()+ax.get_yticklabels() if t.get_visible())
        if ax.get_legend(): assert all(t.get_fontsize() == 29 for t in ax.get_legend().get_texts())
        for line in ax.lines:
            assert line.get_linestyle() == '-' and line.get_linewidth() == 4
            widths.add(line.get_linewidth())
    path = dest / (name + '.png')
    fig.savefig(path, dpi=120, bbox_inches='tight', pad_inches=.08)
    records.append(dict(path=path.name, sha256=sha(path), description=description,
                        figure_inches=fig.get_size_inches().tolist(), dpi=120,
                        resolved_font_names=sorted(fonts), label_pt=46, tick_pt=30, legend_pt=29,
                        line_widths_pt=sorted(widths), all_lines_solid=True, grid=False,
                        axes_titles=False, path_simplify=False, data_decimation=False))
    plt.close(fig)


def spectrogram(ax, data, ref, limits, label):
    f, t, p, _ = data
    mesh = ax.pcolormesh(t, f/1000, relative_db(p, ref), cmap='magma', shading='auto',
                         vmin=limits[0], vmax=limits[1], rasterized=True)
    ax.set(xlim=(t[0], t[-1]), ylim=(0,10))
    ax.set_xticks([.05, .10, .15]); ax.set_yticks([0,5,10])
    identify(ax, label)
    return mesh


def draw(destination):
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=False)
    records = []
    data = {name: load(OUT / f'raw/{name}.npz') for name in CASES}
    data['T3_existing'] = load(OLD_T3)
    display = {name: display_psd(v['audio']) for name,v in data.items()}
    ref = display['T3_existing'][3]
    maximum = max(float(relative_db(v[2], ref).max()) for v in display.values())
    limits = [-40., max(0., float(np.ceil(maximum/5)*5))]
    saturation = {name: dict(max_db=float(relative_db(d[2],ref).max()),
                  fraction_above_0_db=float(np.mean(relative_db(d[2],ref)>0)),
                  fraction_above_color_max=float(np.mean(relative_db(d[2],ref)>limits[1])),
                  fraction_below_color_min=float(np.mean(relative_db(d[2],ref)<limits[0])),
                  bin_count=int(d[2].size)) for name,d in display.items()}
    metrics = json.loads((OUT / 'metrics.json').read_text())
    time = np.arange(10000)/50000
    state_time = np.arange(1,10001)/50000
    mask = state_time >= .18
    spectra = {n:load(OUT/f'raw/{n}_spectra.npz') for n in CASES}
    with context():
        fig, axes = plt.subplots(2,4,figsize=(56,20), sharex=True, sharey=True)
        for index, name in enumerate(CASES):
            row, col = divmod(index,4)
            mesh = spectrogram(axes[row,col], display[name], ref, limits, name)
            if col == 0: axes[row,col].set_ylabel('Frequency [kHz]')
            if row == 1: axes[row,col].set_xlabel('Time [s]')
        colorbar(fig,mesh,axes)
        save(fig,dest,'spectrograms_8','Rows p_s=2.5e6/3e6; columns epsilon_r=8e7/1e8/1.2e8/1.4e8',records)

        fig, axes = plt.subplots(3,3,figsize=(44,29), sharex=True, sharey=True)
        for ax, name in zip(axes.ravel(),('T3_existing', *CASES)):
            mesh = spectrogram(ax,display[name],ref,limits,'Old T3' if name=='T3_existing' else name)
        for ax in axes[-1]: ax.set_xlabel('Time [s]')
        for ax in axes[:,0]: ax.set_ylabel('Frequency [kHz]')
        colorbar(fig,mesh,axes)
        save(fig,dest,'spectrograms_with_existing_T3','Old T3 then C1-C8; identical PSD reference and color limits to eight-condition figure',records)

        fig, axes = plt.subplots(1,2,figsize=(34,12),sharex=True,sharey=True)
        for row,ax in enumerate(axes):
            names=list(CASES)[row*4:row*4+4]
            eps=np.array([CASES[n][1]/1e8 for n in names])
            for side,ch,marker in (('Left','x_l','o'),('Right','x_r','s')):
                dominant=[metrics[n]['frequency_channels'][ch]['dominant_Hz']/1000 for n in names]
                ax.plot(eps,dominant,color=COLORS[side],marker=marker,ms=13,label=side+' displacement maximum')
                for e,n in zip(eps,names):
                    peaks=metrics[n]['frequency_channels'][ch]['principal_peaks']
                    ax.scatter([e]*len(peaks),[p['frequency_Hz']/1000 for p in peaks],
                               s=[50+120*p['relative_power'] for p in peaks],facecolors='none',edgecolors=COLORS[side],marker=marker,zorder=5)
                velocity=ch.replace('x','y')
                ax.scatter(eps,[metrics[n]['frequency_channels'][velocity]['dominant_Hz']/1000 for n in names],
                           marker='x',s=220,color=COLORS[side],linewidths=3,label=side+' velocity maximum')
            identify(ax,rf'$p_s={2.5 if row==0 else 3.0}\times10^6$')
            ax.set(xlabel=r'$\varepsilon_r\ [10^8]$', xlim=(.75,1.45),ylim=(0,3.2))
            ax.set_xticks([.8,1.,1.2,1.4]);ax.set_yticks([0,1,2,3])
            ax.legend(loc='upper left',bbox_to_anchor=(.025,.84))
        axes[0].set_ylabel('Measured frequency [kHz]')
        save(fig,dest,'labial_frequencies','Solid curves displacement maximum; x velocity maximum; open markers all displacement peaks >=10% maximum. Peaks include harmonics, not independent f0.',records)

        fig,axes=plt.subplots(4,4,figsize=(56,32),sharex='row',sharey=True)
        scale=1e6
        for index,name in enumerate(CASES):
            group,col=divmod(index,4)
            for zoom in (0,1):
                ax=axes[group*2+zoom,col]
                keep=time>=.18 if zoom else np.ones(len(time),dtype=bool)
                ax.plot(time[keep],data[name]['audio'][keep]/scale,color=COLORS['Left'])
                ax.set_xlim((.18,.2) if zoom else (0,.2))
                ax.set_xticks([.18,.19,.2] if zoom else [0,.1,.2])
                identify(ax,name)
                if col==0:ax.set_ylabel(r'Pressure [$10^6$ model units]')
                ax.set_xlabel('Time [s]')
        save(fig,dest,'pressure_waveforms','Each pressure group has full0.20s and late20ms rows, one common pressure scale; no per-wave gain',records)

        fig,axes=plt.subplots(2,4,figsize=(56,20),sharex=True,sharey=True)
        for ax,name in zip(axes.ravel(),CASES):
            for n,label,color in ((name,name,COLORS['Left']),('T3_existing','Old T3',COLORS['Old T3'])):
                f,_,p,_=display[n]
                ax.plot(f/1000,relative_db(p.mean(axis=1),ref),color=color,label=label)
            ax.set(xlim=(0,10),ylim=(-80,10));ax.set_xticks([0,5,10]);identify(ax,name)
            ax.legend(loc='lower left')
        for ax in axes[:,0]:ax.set_ylabel('Mean PSD [dB]')
        for ax in axes[-1]:ax.set_xlabel('Frequency [kHz]')
        save(fig,dest,'mean_psd','Mean of all complete display STFT frames, shared oldT3 PSD reference, overlaid existingT3',records)

        for mode in ('traces','spectra'):
            fig,axes=plt.subplots(4,4,figsize=(56,36),sharex=True,sharey='row')
            state_refs={v:max(float(s[f'{v}_{side}'].max()) for s in spectra.values() for side in ('l','r')) for v in ('x','y')}
            for index,name in enumerate(CASES):
                group,col=divmod(index,4)
                for variable,(v,units) in enumerate((('x','Displacement [cm]'),('y','Velocity [cm/s]'))):
                    ax=axes[group*2+variable,col]
                    for side,j in (('Left',variable),('Right',variable+2)):
                        if mode=='traces':
                            ax.plot(state_time[mask],data[name]['diagnostic_samples'][mask,j],color=COLORS[side],label=side)
                        else:
                            channel=v+('_l' if side=='Left' else '_r')
                            ax.plot(spectra[name]['frequency_Hz']/1000,relative_db(spectra[name][channel],state_refs[v]),color=COLORS[side],label=side)
                    identify(ax,name)
                    if mode=='traces':
                        ax.set_xlim(.18,.2);ax.set_xticks([.18,.19,.2])
                    else:
                        ax.set(xlim=(0,5),ylim=(-70,5));ax.set_xticks([0,1,2,3,4,5])
                    if col==0:ax.set_ylabel(units if mode=='traces' else v+' PSD [dB]')
                    ax.set_xlabel('Time [s]' if mode=='traces' else 'Frequency [kHz]')
            for row in range(4):
                if mode=='traces':
                    lo,hi=axes[row,0].get_ylim();axes[row,0].set_ylim(lo,hi+(hi-lo)*.6)
                for ax in axes[row]:ax.legend(loc='upper right')
            save(fig,dest,'labial_'+mode,'Rows low-p x/y then high-p x/y; left/right overlaid; spectra have a global reference per x/y variable',records)

        for kind,terms in (('sources',((4,'Left'),(5,'Right'))),
                           ('outputs_feedback',((8,'Left'),(9,'Right'),(6,'Feedback')))):
            fig,axes=plt.subplots(2,4,figsize=(56,21),sharex=True,sharey=True)
            for ax,name in zip(axes.ravel(),CASES):
                for j,label in terms:
                    ax.plot(state_time[mask],data[name]['diagnostic_samples'][mask,j]/1e6,color=COLORS[label],label=label)
                identify(ax,name);ax.set(xlim=(.18,.2),xlabel='Time [s]');ax.set_xticks([.18,.19,.2])
            lo,hi=axes[0,0].get_ylim();axes[0,0].set_ylim(lo,hi+(hi-lo)*.65)
            for ax in axes.ravel():ax.legend(loc='upper right')
            for ax in axes[:,0]:ax.set_ylabel(r'Pressure terms [$10^6$ model units]')
            save(fig,dest,kind,'Unfiltered algebraic coupled pressure components, late20ms, same scale across conditions',records)

    settings=dict(styles=['science','ieee','no-latex'], font_family=['serif'],font_serif=['STIXGeneral'],
                  mathtext_fontset='cm',text_usetex=False,label_pt=46,tick_pt=30,legend_pt=29,
                  colorbar_label_pt=46,colorbar_tick_pt=30,line_width_pt=4,dpi=120,
                  figure_dimension_reason='Expand physical size from legacy15x10in to preserve type in aggregate panels',
                  psd_reference=ref,psd_reference_definition='Existing T3 maximum full-band display PSD; one scalar for all9 sounds',
                  psd_reference_source=str(OLD_T3),psd_reference_source_sha256=sha(OLD_T3),
                  requested_color_limits_db=[-40,0],actual_color_limits_db=limits,saturation=saturation,
                  stft=dict(window='blackmanharris',duration_s=.024576,overlap=.75,nperseg=245760,noverlap=184320,
                            display_sample_rate_Hz=10000000,complete_frames_only=True,
                            detrend='constant',scaling='density',frequency_limits_Hz=[0,10000]),
                  acoustic_loss_settings_unchanged=True,individual_normalization=False,
                  labial_spectral_references=state_refs,labial_spectral_bin_Hz=10,
                  figures=records)
    write_json(dest/'display_settings.json',settings)
    print(json.dumps(dict(destination=str(dest),reference=ref,limits=limits,saturation=saturation,figures=len(records))),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    draw(parser.parse_args().output)
