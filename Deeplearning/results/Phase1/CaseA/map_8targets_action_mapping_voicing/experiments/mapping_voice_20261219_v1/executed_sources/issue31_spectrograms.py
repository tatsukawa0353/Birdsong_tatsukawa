"""Display revision only: saved audio/errors, legacy panel scale and STFT bounds."""
import argparse
import os
from functools import lru_cache
from pathlib import Path
import shutil
import numpy as np
import matplotlib.pyplot as plt
from . import plot_style
from .acoustic_views import display_psd, relative_db
from .issue31_data import ROOT, OUT, BASE, DEPTHS, TARGETS, SEEDS, folder, read, write, sha, target_path
from .issue31_figures import validate_canvas

OUTPUT = OUT / 'figures/spectrograms_legacy_scale_20261218'
LEGACY = ROOT.parent / 'legacy/analysis/kashika_10*10_2.py'
AXIS_PT = TICK_PT = 46
FIGURE_INCHES = (28, 26)
DPI = 120


@lru_cache(maxsize=32)
def spectrum(path):
    with np.load(path) as values:
        return display_psd(values['audio'])


def record(path):
    return dict(path=os.path.relpath(path, ROOT), bytes=path.stat().st_size, sha256=sha(path))


def verify_panels(fig, axes, times, limits):
    bounds = (float(times[0]), float(times[-1]))
    for ax in axes.ravel():
        assert ax.get_xlim() == bounds and ax.get_ylim() == (0., 10.)
        assert ax.get_xlabel() == 'Time [s]' and ax.get_ylabel() == 'Frequency [kHz]'
        assert ax.xaxis.label.get_fontsize() == ax.yaxis.label.get_fontsize() == AXIS_PT
        assert ax.collections[0].get_clim() == tuple(limits)
        for axis in (ax.xaxis, ax.yaxis):
            visible = [tick.label1 for tick in axis._update_ticks() if tick.label1.get_visible() and tick.label1.get_text()]
            assert len(visible) >= 3
            assert all(label.get_fontsize() == TICK_PT for label in visible)
            boxes = [label.get_window_extent(fig.canvas.get_renderer()) for label in visible]
            for left, right in zip(boxes, boxes[1:]):
                assert not left.overlaps(right), 'Overlapping numeric ticks'
        assert ax.collections[0].get_coordinates()[0, 0, 0] == bounds[0]
        assert ax.collections[0].get_coordinates()[0, -1, 0] == bounds[1]


def render(depths, output=OUTPUT):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    existing_path = output / 'render_manifest.json'
    manifest = read(existing_path) if existing_path.exists() else dict(
        revision='20261218_user_display_revision', input_files={}, images=[],
        axis_label_pt=AXIS_PT, tick_pt=TICK_PT, colorbar_label_pt=AXIS_PT, colorbar_tick_pt=TICK_PT,
        figure_inches=list(FIGURE_INCHES), nominal_panel_inches=[14, 13], dpi=DPI,
        legacy_reference=record(LEGACY), legacy_panel_inches=[12, 12], legacy_label_pt=46, legacy_tick_pt=46,
        style='plot_style.context with user-requested legacy46pt tick override',
        time_coordinate_shift_s=0, STFT_changed=False, acoustic_error_recalculations=0,
        training_trials=0, physics_calls=0, source_sha256=sha(ROOT / 'issue31_spectrograms.py'))
    assert manifest['source_sha256'] == sha(ROOT / 'issue31_spectrograms.py')
    settings = read(BASE / 'display_settings.json')
    limits = settings['color_limits_db']
    for depth in depths:
        for target in TARGETS:
            target_spectrum = spectrum(str(target_path(target)))
            f, times, _, reference = target_spectrum
            assert reference == settings['target_reference_psd'][target]
            for role in ('final', 'selected'):
                name = f'{target}_depth{depth}_{role}_spectrogram_2x2.png'
                path = output / name
                if path.exists():
                    prior = next(r for r in manifest['images'] if r['file'] == name)
                    assert sha(path) == prior['sha256']
                    continue
                input_paths = [target_path(target)]
                errors = []
                with plot_style.context(), plt.rc_context({'xtick.labelsize': TICK_PT, 'ytick.labelsize': TICK_PT}):
                    fig, axes = plt.subplots(2, 2, figsize=FIGURE_INCHES, sharex=False, sharey=False)
                    try:
                        for ax, seed in zip(axes.ravel(), (None, *SEEDS)):
                            wave_path = target_path(target) if seed is None else folder(depth, target, seed) / f'{role}.npz'
                            pf, pt, psd, _ = spectrum(str(wave_path))
                            np.testing.assert_array_equal(pt, times)
                            np.testing.assert_array_equal(pf, f)
                            mesh = ax.pcolormesh(pt, pf / 1000, relative_db(psd, reference), shading='gouraud',
                                cmap=settings.get('cmap', 'magma'), vmin=limits[0], vmax=limits[1], rasterized=True)
                            ax.set(xlabel='Time [s]', ylabel='Frequency [kHz]',
                                   xlim=(float(times[0]), float(times[-1])), ylim=(0, 10),
                                   xticks=[.04, .08, .12, .16], yticks=[0, 2, 4, 6, 8, 10])
                            ax.set_xticklabels(['0.04', '0.08', '0.12', '0.16'])
                            ax.tick_params(axis='both', which='major', labelsize=TICK_PT, labelbottom=True,
                                           labelleft=True, width=2, length=10, direction='in', top=False, right=False)
                            title = 'Target'
                            if seed is not None:
                                summary_path = folder(depth, target, seed) / 'summary.json'
                                error = read(summary_path)[role]['acoustic_error']
                                errors.append(dict(seed=seed, E_total=error, source='saved summary; no recomputation'))
                                title = f'Seed {seed}  |  ' + r'$E_{\rm total}$' + f' = {error:.6f}'
                                input_paths.extend((wave_path, summary_path))
                            ax.set_title(title, loc='left', fontsize=30, pad=20)
                        bar = plot_style.colorbar(fig, mesh, axes)
                        bar.set_label('Relative PSD [dB]', fontsize=AXIS_PT, labelpad=28)
                        bar.ax.tick_params(labelsize=TICK_PT)
                        fig.set_dpi(DPI)
                        audit = validate_canvas(fig)
                        verify_panels(fig, axes, times, limits)
                        fig.savefig(path, dpi=DPI)
                    finally:
                        plt.close(fig)
                for source in input_paths:
                    key = str(source.relative_to(ROOT))
                    current = record(source)
                    if key in manifest['input_files']:
                        assert manifest['input_files'][key] == current
                    manifest['input_files'][key] = current
                manifest['images'].append(dict(file=name, sha256=sha(path), depth=depth, target=target, role=role,
                    seed_errors=errors, time_limits_s=[float(times[0]), float(times[-1])], frequency_kHz=[0, 10],
                    target_max_fullband_PSD_reference=reference, db_limits=limits, cmap='magma', shading='gouraud',
                    all_panel_labels_and_ticks=True, no_horizontal_margin=True, no_tick_overlap=True, **audit))
                write(existing_path, manifest)
                print(name, flush=True)
    for source in manifest['input_files'].values():
        assert sha(ROOT / source['path']) == source['sha256'], 'Read-only input changed'
    manifest['all_inputs_hash_unchanged'] = True
    manifest['complete_depths'] = [d for d in DEPTHS if sum(r['depth'] == d for r in manifest['images']) == 16]
    write(existing_path, manifest)
    source_dest = output / 'renderer.py'
    if source_dest.exists():
        assert sha(source_dest) == manifest['source_sha256']
    else:
        shutil.copyfile(ROOT / 'issue31_spectrograms.py', source_dest)
    lines = ['# Target別スペクトログラム（文字比率・時間範囲の改訂版）', '',
        '保存波形と保存誤差だけから描画。学習・物理計算・音響誤差の再計算0。',
        '前期 `kashika_10*10_2.py` の12×12 inch・軸46pt/目盛46ptを参照し、2×2全体を28×26 inchにした。',
        '全小図に両軸ラベル・数値目盛。横軸は元のSTFT座標の0.012288〜0.184320 s。左右余白と時刻移動なし。',
        '同じTargetの全構造・seed・Final/SelectedでTarget最大PSD参照、magma、−70〜10 dBを共用。', '',
        '| Target | 2層 Final | 2層 Selected | 3層 Final | 3層 Selected | 4層 Final | 4層 Selected |',
        '|---|---|---|---|---|---|---|']
    for target in TARGETS:
        cells = [target]
        for d in DEPTHS:
            for role in ('final', 'selected'):
                item = next((r for r in manifest['images'] if (r['depth'], r['target'], r['role']) == (d, target, role)), None)
                cells.append(f'[{role}]({item["file"]})' if item else '未作成（保存結果待ち）')
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines += ['', '[入力hash・描画設定・機械検査](render_manifest.json)。']
    (output / 'README.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--depths', nargs='+', type=int, choices=DEPTHS, default=list(DEPTHS))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    render(tuple(args.depths), args.output)
