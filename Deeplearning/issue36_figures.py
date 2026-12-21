"""Publication figures for SAC (E2), TD3 and PPO from retained results.

Completed spectrograms are referenced by hash, so a saved-data redraw only
renders the E_total learning curves and the two error comparison figures.
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from .plot_style import context, colorbar, STD_ALPHA
from .issue31_figures import validate_canvas
from .issue31_spectrograms import verify_panels
from .acoustic_views import display_psd, relative_db
from .issue36_data import ROOT, OUT, OLD, BASE, TARGETS, SEEDS, target_path, read, write, sha
from .issue36_analysis import point, csv_read

FIG = OUT / 'figures'
CURRENT_MANIFEST = 'current_manifest.json'
PLOT_CONDITIONS = ('E2', 'TD3', 'PPO')
COLORS = {'E2': '#D55E00', 'TD3': '#0072B2', 'PPO': '#009E73'}
LABELS = {'E2': 'SAC', 'TD3': 'TD3', 'PPO': 'PPO'}
STEPS = np.arange(0, 4097, 128)
ERROR_METRICS = ('E_total', 'E_spec', 'E_env')
ERROR_LABELS = (r'$E_{\rm total}$', r'$E_{\rm spec}$', r'$E_{\rm env}$')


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


def seed_series(rows, target, condition, seed):
    values = sorted((r for r in rows if (r['target'], r['condition'], int(r['seed']))
                     == (target, condition, seed)), key=lambda r: int(r['trial']))
    np.testing.assert_array_equal([int(r['trial']) for r in values], STEPS)
    return [float(r['E_total']) for r in values]


def learning(rows, stage):
    """One axis: the original upper-left mean ± sample SD E_total panel."""
    records = []
    for target in TARGETS:
        with context():
            fig, ax = plt.subplots(figsize=(18, 15))
            for condition in PLOT_CONDITIONS:
                mat = np.array([seed_series(rows, target, condition, seed) for seed in SEEDS])
                assert mat.shape == (3, 33) and np.isfinite(mat).all()
                mean, sd = mat.mean(0), mat.std(0, ddof=1)
                ax.plot(STEPS, mean, color=COLORS[condition], label=LABELS[condition])
                ax.fill_between(STEPS, mean-sd, mean+sd, color=COLORS[condition],
                                alpha=STD_ALPHA, linewidth=0)
            ax.set(xlabel='Training trials', ylabel=ERROR_LABELS[0],
                   xlim=(0, 4096), xticks=[0, 1024, 2048, 3072, 4096])
            ax.legend()
            assert [line.get_label() for line in ax.lines] == list(LABELS.values())
            assert len(fig.axes) == 1 and all(len(line.get_xdata()) == 33 for line in ax.lines)
            records.append(save(fig, stage, f'{target}_learning', 'learning', target=target,
                                points=33, axes=1, metric='E_total', sample_sd_ddof=1,
                                conditions=list(PLOT_CONDITIONS), labels=list(LABELS.values()),
                                input_sha256=sha(OUT/'learning_curves.csv')))
    return records


def endpoint_plots(rows, stage):
    records = []
    x = np.arange(len(TARGETS))
    lookup = {(r['condition'], r['target'], int(r['seed']), r['role']): r for r in rows}
    for role in ('final', 'selected'):
        with context():
            fig, axes = plt.subplots(1, 3, figsize=(48, 16))
            for ax, key, label in zip(axes, ERROR_METRICS, ERROR_LABELS):
                for condition in PLOT_CONDITIONS:
                    mat = np.array([[float(lookup[condition, t, seed, role][key])
                                     for t in TARGETS] for seed in SEEDS])
                    assert mat.shape == (3, 8) and np.isfinite(mat).all()
                    mean, sd = mat.mean(0), mat.std(0, ddof=1)
                    ax.plot(x, mean, color=COLORS[condition], label=LABELS[condition])
                    ax.fill_between(x, mean-sd, mean+sd, color=COLORS[condition],
                                    alpha=STD_ALPHA, linewidth=0)
                    for seed in SEEDS:
                        ax.scatter(x+(seed-1)*.05, mat[seed], color=COLORS[condition],
                                   marker=('o','s','^')[seed], s=65)
                ax.set(xlabel='Target', ylabel=label, xticks=x, xticklabels=list(TARGETS))
                ax.legend()
                assert [line.get_label() for line in ax.lines] == list(LABELS.values())
            records.append(save(fig, stage, f'{role}_errors', 'errors', role=role,
                                metrics=list(ERROR_METRICS), conditions=list(PLOT_CONDITIONS),
                                labels=list(LABELS.values()), sample_sd_ddof=1,
                                input_sha256=sha(OUT/'endpoints.csv')))
    return records


def spec_key(record):
    return record['target'], record['condition'], record['role']


def existing_spectrograms():
    """Access the original records read-only, including external SAC-E2 images."""
    records = {}
    for manifest in (OLD/'figures/manifest.json', FIG/'manifest.json', FIG/CURRENT_MANIFEST):
        if not manifest.exists():
            continue
        for row in read(manifest):
            if row['kind'] != 'spectrogram' or row['condition'] not in PLOT_CONDITIONS:
                continue
            key = spec_key(row)
            if key in records:
                assert records[key]['sha256'] == row['sha256']
            records[key] = row
    return records


def figure_index(records):
    specs = {spec_key(r): r for r in records if r['kind']=='spectrogram'}
    def link(r, text):
        return f'[{text}]({os.path.relpath(ROOT/r["path"], FIG)})'
    lines = ['# MAP8・SAC/TD3/PPO比較図', '',
        'SACはIssue #34のE2を指す。SACのスペクトログラム16枚は既存図への参照。'
        'TD3/PPOの32枚も既存描画を使用する。学習曲線はE_totalの3seed平均±標本SD、全33評価点。',
        '', '| Target | SAC Final | SAC Selected | TD3 Final | TD3 Selected | PPO Final | PPO Selected | E_total学習曲線 |',
        '|---|---|---|---|---|---|---|---|']
    for target in TARGETS:
        cells = [target]
        for condition in PLOT_CONDITIONS:
            for role in ('final','selected'):
                cells.append(link(specs[target,condition,role], role.capitalize()))
        r = next(r for r in records if r['kind']=='learning' and r['target']==target)
        cells.append(link(r, 'Learning'))
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['', '誤差比較（E_total, E_spec, E_env）：', '']
    lines.extend(f'- {link(r, Path(r["path"]).name)}' for r in records if r['kind']=='errors')
    lines += ['', '[現行図のハッシュ・描画設定](current_manifest.json)。'
              '計算完了時のmanifest.jsonは履歴として保持している。']
    return '\n'.join(lines)+'\n'


def all_figures(*, existing_only=False):
    """Render only the registered publication set; preserve matching spectra."""
    FIG.mkdir(parents=True, exist_ok=True)
    known = existing_spectrograms()
    records = []
    with TemporaryDirectory(prefix='.render-', dir=FIG) as folder:
        stage = Path(folder)
        for target in TARGETS:
            for condition in PLOT_CONDITIONS:
                for role in ('final', 'selected'):
                    key = target, condition, role
                    if key in known:
                        r = known[key]
                        assert sha(ROOT/r['path']) == r['sha256']
                        records.append(r)
                    else:
                        if existing_only:
                            raise FileNotFoundError(f'Retained spectrogram missing: {key}')
                        assert condition in ('TD3','PPO')
                        records.append(spectrogram(target, condition, role, stage))
        records.extend(learning(csv_read(OUT/'learning_curves.csv'), stage))
        records.extend(endpoint_plots(csv_read(OUT/'endpoints.csv'), stage))
        assert len(records)==58 and sum(r['kind']=='spectrogram' for r in records)==48

        # Publish only after every plot has passed canvas/image checks.
        for r in records:
            dest = ROOT/r['path']
            source = stage/dest.name
            if source.exists() and dest.parent == FIG:
                assert sha(source)==r['sha256']
                if not dest.exists() or sha(dest)!=r['sha256']:
                    os.replace(source, dest)
            assert sha(dest)==r['sha256']
        write(FIG/CURRENT_MANIFEST, records)
        (FIG/'README.md').write_text(figure_index(records))
    return records


if __name__ == '__main__':
    all_figures(existing_only=True)
