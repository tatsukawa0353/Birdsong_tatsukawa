"""Saved-wave publication figures; every spectrogram panel is self contained."""
import argparse
import hashlib
import io
from functools import lru_cache
import os
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import wavfile
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from .plot_style import context, colorbar, STD_ALPHA
from .acoustic_views import display_psd, relative_db
from .issue31_data import (ROOT, OUT, BASE, DEPTHS, NEW_DEPTHS, TARGETS, SEEDS,
                           folder, read, write, sha, target_data, target_path)
from .issue31_analysis import csv_read, endpoints

COLORS = {2: '#0072B2', 3: '#D55E00', 4: '#009E73'}
MARKERS = ('o', 's', '^')
METRICS = ('E_total', 'E_spec', 'E_env', 'J')
LABELS = {'E_total': r'$E_{\rm total}$', 'E_spec': r'$E_{\rm spec}$',
          'E_env': r'$E_{\rm env}$', 'J': r'$J$'}
FIG = OUT / 'figures'
ITEMS = []
RESUME = False
STAGE = None


@lru_cache(maxsize=32)
def display(path):
    with np.load(path) as z:
        return display_psd(z['audio'])


def input_record(path):
    return dict(path=str(Path(path).relative_to(ROOT)), sha256=sha(path))


def validate_canvas(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.bbox
    outside = []
    # Axis._update_ticks filters out-of-view tick labels at draw time. findobj
    # also sees those dormant Text objects, whose bboxes may be far off canvas.
    artists = list(fig.texts)
    for legend in fig.legends:
        artists.extend(legend.get_texts())
    for ax in fig.axes:
        artists.extend([ax.title, ax._left_title, ax._right_title,
                        ax.xaxis.label, ax.yaxis.label,
                        ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()])
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis._update_ticks():
                artists.extend((tick.label1, tick.label2))
        artists.extend(ax.texts)
        if ax.get_legend() is not None:
            artists.extend(ax.get_legend().get_texts())
    for artist in artists:
        if artist.get_visible() and artist.get_text().strip():
            bb = artist.get_window_extent(renderer)
            if bb.width and bb.height and (bb.x0 < -1 or bb.y0 < -1 or bb.x1 > box.x1 + 1 or bb.y1 > box.y1 + 1):
                outside.append(artist.get_text())
    assert not outside, f'Clipped text: {outside}'
    return dict(text_clipping=False, canvas_pixels=[int(box.width), int(box.height)])


def save(fig, name, **metadata):
    path = FIG / f'{name}.png'
    if path.exists() and not RESUME:
        raise FileExistsError(f'Use a new --output for redraw: {path}')
    fig.set_dpi(100)
    audit = validate_canvas(fig)
    reused = path.exists()
    if reused:
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=100)
        assert hashlib.sha256(buffer.getvalue()).hexdigest() == sha(path), 'Existing image differs; use a new --output'
    else:
        fig.savefig(path, dpi=100)
    plt.close(fig)
    ITEMS.append(dict(file=path.name, image_sha256=sha(path), **audit,
        renderer_source_sha256=sha(ROOT / 'issue31_figures.py'),
        existing_image_verified_without_overwrite=reused,
        style=dict(context='plot_style.context', label_pt=46, tick_pt=30, legend_pt=29,
                   linewidth=4, all_lines_solid=True, grid=False), **metadata))
    if STAGE is not None:
        write(FIG / f'figures_{STAGE}.json', ITEMS)
    print(path.name, flush=True)


def panel_label(ax, text):
    ax.text(.98, .98, text, transform=ax.transAxes, ha='right', va='top', fontsize=30)


def seed_legend(fig):
    handles = [Line2D([], [], color='#555555', marker=MARKERS[s], linestyle='None',
                      markersize=10, label=f'Seed {s}') for s in SEEDS]
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False)


def comparisons(depths):
    settings = read(BASE / 'display_settings.json')
    limits = settings['color_limits_db']
    assert limits == [-70., 10.]
    audio_index = []
    for d in depths:
        for t in TARGETS:
            target, _ = target_data(t)
            ref = display(str(target_path(t)))[3]
            assert ref == settings['target_reference_psd'][t]
            peak = float(abs(target).max())
            for role in ('final', 'selected'):
                inputs = [input_record(target_path(t))]
                errors = []
                with context():
                    fig, axes = plt.subplots(2, 2, figsize=(34, 26), sharex=False, sharey=False)
                    for ax, seed in zip(axes.ravel(), (None, *SEEDS)):
                        path = target_path(t) if seed is None else folder(d, t, seed) / f'{role}.npz'
                        f, tt, psd, _ = display(str(path))
                        mesh = ax.pcolormesh(tt, f / 1000, relative_db(psd, ref), shading='auto',
                            cmap='magma', vmin=limits[0], vmax=limits[1], rasterized=True)
                        ax.set(xlabel='Time [s]', ylabel='Frequency [kHz]', xlim=(0, .20), ylim=(0, 10),
                               xticks=[0, .05, .10, .15, .20], yticks=[0, 2, 4, 6, 8, 10])
                        ax.set_xticklabels(['0.00', '0.05', '0.10', '0.15', '0.20'])
                        ax.tick_params(labelbottom=True, labelleft=True)
                        title = 'Target'
                        if seed is not None:
                            summary = read(folder(d, t, seed) / 'summary.json')
                            error = summary[role]['acoustic_error']
                            title = f'Seed {seed}  |  ' + r'$E_{\rm total}$' + f' = {error:.6f}'
                            errors.append(dict(seed=seed, E_total=error, adopted_trial=summary[role]['episodes']))
                            inputs.append(input_record(path))
                            if d == 2:
                                wav = BASE / f'audio/{t}_s{seed}_{role}.wav'
                            else:
                                wav = OUT / f'audio/depth_{d}_{t}_s{seed}_{role}.wav'
                                wav.parent.mkdir(exist_ok=True)
                                with np.load(path) as z:
                                    wavfile.write(wav, 50000, (z['audio'] / peak).astype(np.float32))
                            audio_index.append(dict(depth=d, target=t, seed=seed, role=role,
                                raw_npz=os.path.relpath(path, OUT), wav=os.path.relpath(wav, OUT),
                                Target_wav=os.path.relpath(BASE / f'audio/{t}_Target.wav', OUT),
                                gain=1 / peak, E_total=error))
                        ax.set_title(title, loc='left', fontsize=30, pad=18)
                    bar = colorbar(fig, mesh, axes, label='Relative PSD [dB]')
                    assert len(fig.axes) == 5
                    for ax in axes.ravel():
                        assert ax.get_xlabel() == 'Time [s]' and ax.get_ylabel() == 'Frequency [kHz]'
                        assert all(tick.get_visible() for tick in ax.get_xticklabels() + ax.get_yticklabels())
                        assert ax.xaxis.label.get_fontsize() == ax.yaxis.label.get_fontsize() == 46
                        assert ax.collections[0].get_clim() == tuple(limits)
                    assert bar.ax.yaxis.label.get_fontsize() == 46
                    save(fig, f'{t}_depth{d}_{role}_spectrogram_2x2', kind='spectrogram_2x2',
                        depth=d, target=t, role=role, input_files=inputs, seed_errors=errors,
                        time_s=[0, .2], frequency_kHz=[0, 10], color_limits_db=limits,
                        target_max_fullband_PSD_reference=ref, cmap='magma',
                        every_panel_axis_labels_and_numeric_ticks=True, common_colorbar=True,
                        STFT_center_support_s=[float(tt[0]), float(tt[-1])],
                        edge_display='Empty outside measured STFT centers; no padding/extrapolation',
                        calibration='Relative PSD, not calibrated dB SPL', individual_peak_normalization=False)
    from .issue30_analysis import csv_write
    csv_write(OUT / ('audio_index_baseline.csv' if depths == (2,) else 'audio_index_new.csv'), audio_index)


def learning():
    steps = np.arange(0, 4097, 128)
    for t in TARGETS:
        with context():
            fig, axes = plt.subplots(2, 2, figsize=(34, 26))
            for ax, metric in zip(axes.ravel(), METRICS):
                for d in DEPTHS:
                    mat = []
                    for seed in SEEDS:
                        curve = read(folder(d, t, seed) / 'curve.json.gz')
                        assert [r['episodes'] for r in curve] == list(steps)
                        mat.append([r['acoustic_error'] if metric == 'E_total' else r['weighted_loss'] if metric == 'J'
                                    else r['acoustic_components']['log_spectral' if metric == 'E_spec' else 'envelope'] for r in curve])
                    mat = np.asarray(mat)
                    mean, sd = mat.mean(0), mat.std(0, ddof=1)
                    ax.plot(steps, mean, color=COLORS[d], label=f'{d} layers')
                    ax.fill_between(steps, mean - sd, mean + sd, color=COLORS[d], alpha=STD_ALPHA, linewidth=0)
                ax.set(xlabel='Training trials', ylabel=LABELS[metric], xlim=(0, 4096))
                ax.legend(loc='upper right')
            save(fig, f'{t}_learning_depths', kind='learning', target=t, observed_points=33,
                 sample_sd_ddof=1, smoothed=False, subsampled=False)


def endpoint_figures():
    data = endpoints()
    x = np.arange(8)
    for role in ('final', 'selected'):
        with context():
            fig, axes = plt.subplots(2, 2, figsize=(38, 26))
            for ax, metric in zip(axes.ravel(), METRICS):
                for d in DEPTHS:
                    mat = np.array([[next(r[metric] for r in data if (r['depth'], r['target'], r['seed'], r['role']) == (d, t, seed, role))
                                     for t in TARGETS] for seed in SEEDS])
                    mean, sd = mat.mean(0), mat.std(0, ddof=1)
                    ax.plot(x, mean, color=COLORS[d], label=f'{d} layers')
                    ax.fill_between(x, mean - sd, mean + sd, color=COLORS[d], alpha=STD_ALPHA, linewidth=0)
                    for seed in SEEDS:
                        ax.scatter(x + (seed - 1) * .06, mat[seed], marker=MARKERS[seed], color=COLORS[d], s=100)
                ax.set(xlabel='Target', ylabel=LABELS[metric], xticks=x, xticklabels=list(TARGETS))
                ax.legend(loc='upper right')
            seed_legend(fig)
            save(fig, f'{role}_errors_all_targets', kind='endpoint_errors', role=role, sample_sd_ddof=1,
                 individual_seeds=True, seed_markers={str(s): MARKERS[s] for s in SEEDS})
        with context():
            fig, axes = plt.subplots(1, 3, figsize=(46, 15))
            for ax, (key, scale, label) in zip(axes, (
                ('epsilon_l', 1e6, r'$\varepsilon_l$ [$10^6$ model units]'),
                ('ps', 1e6, r'$p_s$ [$10^6$ model units]'),
                ('f0_l', 1e3, r'$f_{0,l}$ [$10^3$ coefficient units]'))):
                idx = {'epsilon_l': 0, 'ps': 2, 'f0_l': 3}[key]
                ax.plot(x, [c[idx] / scale for c in TARGETS.values()], color='#222222', label='Target')
                for d in DEPTHS:
                    mat = np.array([[next(r[key] for r in data if (r['depth'], r['target'], r['seed'], r['role']) == (d, t, seed, role))
                                     / scale for t in TARGETS] for seed in SEEDS])
                    mean, sd = mat.mean(0), mat.std(0, ddof=1)
                    ax.plot(x, mean, color=COLORS[d], label=f'{d} layers')
                    ax.fill_between(x, mean - sd, mean + sd, color=COLORS[d], alpha=STD_ALPHA, linewidth=0)
                    for seed in SEEDS:
                        ax.scatter(x + (seed - 1) * .06, mat[seed], marker=MARKERS[seed], color=COLORS[d], s=110)
                ax.set(xlabel='Target', ylabel=label, xticks=x, xticklabels=list(TARGETS))
                ax.legend(loc='upper right')
            seed_legend(fig)
            save(fig, f'{role}_physical_controls', kind='controls', role=role, sample_sd_ddof=1,
                 f0_is_coefficient_not_audio_frequency=True)


def feature_figures():
    rows = csv_read(OUT / 'acoustic_features.csv')
    def available(row, key):
        return row[key] != '' and not (key == 'SE' and row['SE_zero_gate_flag'] == 'True')
    metrics = [('f0_Hz', 'F0 estimate [Hz]'), ('SE', 'Spectral entropy'),
               ('legacy_HNR_dB', 'HNR [dB]'), ('SCI', 'SCI')]
    limits = {}
    for key, _ in metrics:
        values = [float(r[key]) for r in rows if available(r, key)]
        span = max(np.ptp(values), .1)
        limits[key] = [min(values) - span * .20, max(values) + span * .10]
    for role in ('final', 'selected'):
        with context():
            fig, axes = plt.subplots(8, 4, figsize=(64, 76), sharey='col')
            for ri, t in enumerate(TARGETS):
                target = next(r for r in rows if r['target'] == t and r['role'] == 'Target')
                for col, (key, label) in enumerate(metrics):
                    ax = axes[ri, col]
                    if available(target, key):
                        ax.plot([0], [float(target[key])], color='#222222', marker='D', markersize=11)
                    else:
                        ax.text(0, .04, 'NA', transform=ax.get_xaxis_transform(), ha='center', fontsize=29)
                    for pos, d in enumerate(DEPTHS, 1):
                        group = [next(r for r in rows if (r['target'], r['depth'], r['seed'], r['role']) == (t, str(d), str(s), role)) for s in SEEDS]
                        absent = []
                        for seed, row in enumerate(group):
                            if not available(row, key):
                                absent.append(str(seed))
                                continue
                            value = float(row[key])
                            ax.plot([pos + (seed - 1) * .17], [value], marker=MARKERS[seed], color=COLORS[d], markersize=10)
                        if absent:
                            ax.text(pos, .04, 'NA: ' + ','.join(absent), transform=ax.get_xaxis_transform(), ha='center', fontsize=29)
                        valid = [float(r[key]) for r in group if available(r, key)]
                        if len(valid) == 3:
                            ax.errorbar(pos, np.mean(valid), yerr=np.std(valid, ddof=1), fmt='D',
                                        color=COLORS[d], capsize=6, markersize=8, linestyle='-')
                        if key == 'SE' and any(r['SE_zero_gate_flag'] == 'True' for r in group):
                            ax.text(pos, .12, '0*', transform=ax.get_xaxis_transform(), ha='center', fontsize=29)
                    ax.set(xlabel='Architecture', ylabel=label, xticks=[0, 1, 2, 3],
                           xticklabels=['Target', '2', '3', '4'], xlim=(-.45, 3.5), ylim=limits[key])
                    panel_label(ax, t)
            seed_legend(fig)
            save(fig, f'{role}_acoustic_features', kind='legacy_features', role=role,
                shared_y_limits=limits, NA_explicit=True, mean_and_sample_SD_only_if_all_three_valid=True,
                SE_zero_legacy_returns_plotted_as_NA=True,
                zero_star='SE legacy gate/invalid/silence return; not measured zero entropy',
                seed_markers={str(s): MARKERS[s] for s in SEEDS}, native_sounds=0)


def baseline_structure():
    for role in ('final', 'selected'):
        with context():
            fig, axes = plt.subplots(3, 4, figsize=(60, 38))
            for col, t in enumerate(('T1', 'T2', 'T5', 'T6')):
                target, _ = target_data(t)
                peak = float(abs(target).max())
                signals = [(target, 'Target', '#222222')]
                for s in SEEDS:
                    with np.load(folder(2, t, s) / f'{role}.npz') as z:
                        signals.append((z['audio'].copy(), f'seed {s}', COLORS[s + 2]))
                f0, p0 = signal.welch(target[2000:], fs=50000, nperseg=8000, noverlap=0)
                ref = float(p0.max())
                for wave, label, color in signals:
                    steady = wave[2000:] - np.mean(wave[2000:])
                    f, p = signal.welch(steady, fs=50000, nperseg=8000, noverlap=0)
                    ac = signal.correlate(steady, steady, mode='full', method='fft')[len(steady) - 1:]
                    ac /= max(float(ac[0]), 1e-30)
                    axes[0, col].plot(np.arange(10000)[7000:8001] / 50000, wave[7000:8001] / peak, color=color, label=label)
                    axes[1, col].plot(f / 1000, relative_db(p, ref), color=color, label=label)
                    axes[2, col].plot(np.arange(len(ac)) / 50, ac, color=color, label=label)
                axes[0, col].set(xlabel='Time [s]', ylabel='Pressure / Target peak', xlim=(.14, .16))
                axes[1, col].set(xlabel='Frequency [kHz]', ylabel='Relative Welch PSD [dB]', xlim=(0, 3), ylim=(-70, 10))
                axes[2, col].set(xlabel='Lag [ms]', ylabel='Autocorrelation', xlim=(0, 8), ylim=(-1, 1.05))
                for ax in axes[:, col]:
                    panel_label(ax, t)
                axes[0, col].legend(loc='lower right')
            save(fig, f'baseline_{role}_waveform_PSD_AC', kind='saved_signal_diagnostics', role=role,
                 targets=['T1', 'T2', 'T5', 'T6'], native_sounds=0, steady_ROI_s=[.04, .2],
                 waveform_ROI_s=[.14, .16], interpretation='Descriptive; no unique F0 or period-doubling claim')


def index():
    items = []
    for stage in ('baseline', 'new', 'summary'):
        path = FIG / f'figures_{stage}.json'
        if path.exists():
            items.extend(read(path))
    comparisons = [r for r in items if r['kind'] == 'spectrogram_2x2']
    lines = ['# MAP8音・深さ比較の図索引', '',
             '各リンクはTarget・seed 0・seed 1・seed 2の2×2。全小図に両軸と数値目盛を表示。',
             '同じTargetの全構造・Final/SelectedでTarget最大PSD参照と−70〜10 dBを共有する。相対PSDでありdB SPLではない。', '',
             '| Target | 2層 Final | 2層 Selected | 3層 Final | 3層 Selected | 4層 Final | 4層 Selected |',
             '|---|---|---|---|---|---|---|']
    for t in TARGETS:
        cells = [t]
        for d in DEPTHS:
            for role in ('final', 'selected'):
                item = next((r for r in comparisons if (r['depth'], r['target'], r['role']) == (d, t, role)), None)
                cells.append(f'[{role}]({item["file"]})' if item else '未作成')
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', '追加の比較図（FinalとSelectedは別ファイル）：', '']
    for item in items:
        if item['kind'] != 'spectrogram_2x2':
            lines.append(f'- [{item["file"]}]({item["file"]})')
    (FIG / 'README.md').write_text('\n'.join(lines) + '\n')
    write(FIG / 'figure_audit.json', dict(passed=all(not r['text_clipping'] for r in items),
        figures=len(items), spectrograms=len(comparisons), expected_spectrograms=48,
        every_spectrogram_panel_axes_and_ticks=all(r['every_panel_axis_labels_and_numeric_ticks'] for r in comparisons),
        input_and_image_hashes_retained=True,
        renderer_source_sha256=sha(ROOT / 'issue31_figures.py')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('baseline', 'baseline_diagnostics', 'new', 'summary', 'index'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true', help='Require byte-identical re-render of existing PNGs; never overwrite them')
    args = parser.parse_args()
    RESUME = args.resume
    STAGE = args.stage
    if args.output is not None:
        FIG = args.output
    FIG.mkdir(parents=True, exist_ok=True)
    if args.stage == 'baseline_diagnostics':
        ITEMS = read(FIG / 'figures_baseline.json')
        STAGE = 'baseline'
        baseline_structure()
    if args.stage == 'baseline':
        comparisons((2,))
        baseline_structure()
    elif args.stage == 'new':
        comparisons(NEW_DEPTHS)
    elif args.stage == 'summary':
        learning()
        endpoint_figures()
        feature_figures()
    if args.stage not in ('index', 'baseline_diagnostics'):
        write(FIG / f'figures_{args.stage}.json', ITEMS)
    index()
