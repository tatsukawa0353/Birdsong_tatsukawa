"""Plot the saved Case A SAC128 lambda=.75 Final audio without simulation."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np

from . import plot_style
from .acoustic_views import display_psd, relative_db
from .plotting import TARGET_FS, NPERSEG, NOVERLAP, WINDOW_TYPE
from .result_paths import ROOT, resolve


BASE = resolve(ROOT / 'results/phase1_caseA_sac128_reward_weights')
TARGET = resolve(ROOT / 'results/phase1_3d_domain_diagnostics/diagnostics/target.npz')
DEFAULT_OUTPUT = BASE / 'figures/lambda_0p75_final_4096_20261204'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def file_record(path):
    return dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                sha256=sha256(path), resolved_path=str(path.resolve(strict=True).relative_to(ROOT)),
                symlink=os.readlink(path) if path.is_symlink() else None)


def load_audio(path, field):
    with np.load(path, allow_pickle=False) as data:
        audio = data[field].copy()
        assert int(data['rate']) == 50000 and float(data['duration_s']) == .2
    assert audio.shape == (10000,) and np.isfinite(audio).all()
    return audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='New directory; existing destinations are rejected.')
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)

    # Include symlink contents and destinations; never rewrite frozen records.
    protected_paths = sorted({p for p in BASE.rglob('*') if p.is_file()} | {TARGET})
    protected = [file_record(p) for p in protected_paths]
    sources = read_json(BASE / 'figure_sources.json')
    display = sources['display']
    original = next(p for p in sources['images'] if p['path'] == 'figures/audio_final.png')
    assert sha256(BASE / original['path']) == original['sha256']
    assert (TARGET_FS, NPERSEG, NOVERLAP, WINDOW_TYPE) == (
        display['display_rate'], display['nperseg'], display['noverlap'], display['window'])
    assert display['frequency_hz'] == [0, 10000]
    assert display['db_limits'] == original['db_limits'] == [-70., 10.]
    assert display['cmap'] == 'magma'
    manifest = read_json(BASE / 'manifest.json')
    assert sha256(TARGET) == manifest['target_sha256']

    audios = {'Target': load_audio(TARGET, 'target')}
    inputs = [dict(label='Target', **file_record(TARGET))]
    for seed in range(3):
        run = BASE / f'runs/lambda_0p75/seed_{seed}'
        config = read_json(run / 'config.json')
        summary = read_json(run / 'summary.json')
        assert config['seed'] == seed and config['method'] == 'SAC'
        assert config['net_arch'] == [128, 128] and config['spectral_weight'] == .75
        assert config['settings']['episodes'] == summary['training']['episodes'] == 4096
        assert summary['final']['episodes'] == 4096
        assert config['target_sha256'] == summary['target_sha256'] == sha256(TARGET)
        path = run / 'final.npz'
        assert sha256(path) == summary['artifact_sha256']['final.npz']
        audios[f'Seed {seed}'] = load_audio(path, 'audio')
        inputs.append(dict(label=f'Seed {seed}', role='final', training_steps=4096,
                           config=file_record(run / 'config.json'),
                           summary=file_record(run / 'summary.json'), **file_record(path)))

    reference = float(display['target_reference_psd'])
    spectra = {label: display_psd(audio, rate=50000) for label, audio in audios.items()}
    assert spectra['Target'][3] == reference
    frequency, time = spectra['Target'][:2]
    for f, t, _, _ in spectra.values():
        np.testing.assert_array_equal(f, frequency)
        np.testing.assert_array_equal(t, time)
    views = {label: relative_db(spectrum[2], reference) for label, spectrum in spectra.items()}
    limits = display['db_limits']
    settings = dict(
        case='A', method='SAC', net_arch=[128, 128], spectral_weight=.75,
        role='final', training_steps=4096, panel_order=list(audios),
        source_audio_rate_hz=50000, source_duration_s=.2,
        display_stft=dict(rate_hz=TARGET_FS, window=WINDOW_TYPE, nperseg=NPERSEG,
                          noverlap=NOVERLAP, detrend='constant', scaling='density', mode='psd',
                          complete_windows_only=True, resampling='acoustics.resample (resample_poly)'),
        target_reference_psd=reference, reference_definition='Target maximum full-band display PSD',
        db_definition='10*log10(max(PSD / target_reference_psd, 1e-12))',
        db_limits=limits, cmap=display['cmap'], shading='gouraud',
        frequency_limits_hz=[0, 10000], time_limits_s=[float(time[0]), float(time[-1])],
        style='Deeplearning.plot_style.context', axis_label_pt=46, tick_pt=30,
        colorbar_label_pt=46, colorbar_tick_pt=30, colorbar_label_pad_pt=28, panel_label_pt=30,
        font_serif='STIXGeneral', mathtext_fontset='cm', dpi=120,
        comparison_inches=[44, 11], individual_inches=[14, 11],
        individual_normalization=False, training_steps_executed=0, physics_calls=0)

    def panel(ax, label):
        mesh = ax.pcolormesh(time, frequency / 1000, views[label],
                             shading=settings['shading'], cmap=settings['cmap'],
                             vmin=limits[0], vmax=limits[1], rasterized=True)
        ax.set(xlim=settings['time_limits_s'], ylim=(0, 10), xlabel='Time [s]')
        ax.set_xticks([.05, .10, .15], ['0.05', '0.10', '0.15'])
        ax.set_yticks([0, 2, 4, 6, 8, 10])
        # Necessary panel identity only; no global title or experiment annotation.
        ax.set_title(label, fontsize=30, pad=16)
        ax.grid(False, which='both')
        return mesh

    def add_colorbar(fig, mesh, axes):
        bar = plot_style.colorbar(fig, mesh, axes)
        bar.set_label('Relative PSD [dB]', fontsize=46,
                      labelpad=settings['colorbar_label_pad_pt'])

    output.mkdir(parents=True, exist_ok=False)
    image_records = []

    def save(fig, filename, labels):
        path = output / filename
        try:
            fig.savefig(path, dpi=settings['dpi'])
            image_records.append(dict(path=filename, sha256=sha256(path),
                                      bytes=path.stat().st_size, panels=labels))
        finally:
            plt.close(fig)

    with plot_style.context():
        fig, axes = plt.subplots(1, 4, figsize=settings['comparison_inches'],
                                 sharex=True, sharey=True, layout='constrained')
        for ax, label in zip(axes, audios):
            mesh = panel(ax, label)
        axes[0].set_ylabel('Frequency [kHz]')
        add_colorbar(fig, mesh, axes)
        save(fig, 'comparison_target_seed0_seed1_seed2.png', list(audios))

        for label, filename in zip(audios, ('target.png', 'seed_0_final.png',
                                           'seed_1_final.png', 'seed_2_final.png')):
            fig, ax = plt.subplots(figsize=settings['individual_inches'], layout='constrained')
            mesh = panel(ax, label)
            ax.set_ylabel('Frequency [kHz]')
            add_colorbar(fig, mesh, [ax])
            save(fig, filename, [label])

    assert protected == [file_record(p) for p in protected_paths], 'Existing source/output changed'
    metadata = dict(
        created_at=datetime.now(ZoneInfo('Asia/Tokyo')).isoformat(), settings=settings,
        inputs=inputs, original_figure=file_record(BASE / original['path']),
        original_figure_metadata=file_record(BASE / 'figure_sources.json'),
        source_code=[file_record(p) for p in (Path(__file__), ROOT / 'acoustic_views.py',
                     ROOT / 'acoustics.py', ROOT / 'plotting.py', ROOT / 'plot_style.py',
                     ROOT / 'result_paths.py', ROOT / 'issue22_figures.py')],
        versions={p: importlib.metadata.version(p) for p in
                  ('numpy', 'scipy', 'matplotlib', 'SciencePlots')},
        images=image_records,
        display_statistics={label: dict(minimum_db=float(db.min()), maximum_db=float(db.max()),
                            below_color_min_fraction=float(np.mean(db < limits[0])),
                            above_color_max_fraction=float(np.mean(db > limits[1])))
                            for label, db in views.items()},
        protected_files=protected, protected_files_unchanged=True)
    with (output / 'render_metadata.json').open('x') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(dict(output=str(output), images=len(image_records),
                          time_limits_s=settings['time_limits_s'], db_limits=limits,
                          protected_files_unchanged=len(protected))))


if __name__ == '__main__':
    main()
