"""Eight preregistered Case B physical diagnostics; no learning or search.

Run as a package from the repository parent. `generate` refuses existing output;
`analyse` only reads saved simulations. The original model/ranges are untouched.
"""
import argparse
import csv
import ctypes as ct
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .result_paths import ROOT, resolve
from .model import BirdModel, LIBRARY, DT, vector
from .model_env import AudioDecimator
from .issue27g_native import probe, snapshot, PROBE, CHANNELS
from .issue27f_prepare import features

OUT = resolve(ROOT / 'results/Phase1/CaseB/target_diagnostics/epsilon_right_20261130')
PREVIOUS = resolve(ROOT / 'results/Phase1/CaseB/3targets_3d4d')
OLD_T3 = resolve(PREVIOUS / 'preflight/T3/target.npz')
CASES = {f'C{i+1}': np.array([3.5e7, e, p, 4.9e4, 4.9e4])
         for i, (p, e) in enumerate((p, e) for p in (2.5e6, 3e6)
                                    for e in (8e7, 1e8, 1.2e8, 1.4e8))}
CORE = ('native/model.cpp', 'model.py', 'model_env.py', 'build/libbirdsong.so',
        'issue27_probe.cpp', 'issue27g_native.py', 'issue27f_prepare.py',
        'acoustics.py', 'acoustic_views.py', 'plotting.py', 'plot_style.py',
        'result_paths.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x))
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    default=convert, allow_nan=False) + '\n')


def write_csv(path, rows):
    rows = list(rows)
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def load(path):
    with np.load(resolve(path), allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


class DiagnosticCaseB(BirdModel):
    """Independent input validation, used only by this physical experiment."""
    right_f0 = 49000.

    def _controls(self, controls):
        c = vector(controls, 5).copy()
        low = np.array([2.5e7, 2e7, 2.5e6, 49000., 49000.])
        high = np.array([5e7, 1.4e8, 4e6, 8e5, 49000.])
        if np.any(c < low) or np.any(c > high):
            raise ValueError('Outside this diagnostic wrapper bounds')
        return c


def inventory():
    paths = sorted((ROOT / 'results').rglob('*'))
    paths += [ROOT / p for p in CORE]
    cache, records = {}, []
    for path in paths:
        if not path.is_file(): continue
        real = path.resolve()
        if real not in cache: cache[real] = sha(real)
        records.append(dict(path=str(path.relative_to(ROOT)), size_bytes=path.stat().st_size,
                            sha256=cache[real], symlink=path.readlink().as_posix() if path.is_symlink() else None))
    return records


def duplicate_check():
    checked, matches = [], []
    for path in sorted((ROOT / 'results/Phase1/CaseB').rglob('*.npz')):
        if OUT in path.parents: continue
        with np.load(path, allow_pickle=False) as z:
            if 'controls' not in z or z['controls'].shape != (5,): continue
            c = z['controls']
        checked.append(dict(path=str(path.relative_to(ROOT)), controls=c.tolist()))
        for name, requested in CASES.items():
            if np.array_equal(c, requested): matches.append(dict(case=name, path=str(path.relative_to(ROOT))))
    return dict(checked_count=len(checked), checked=checked, exact_matches=matches,
                historical_learning_right_epsilon_bounds=[2e7, 5e7],
                comparison_only_T3=dict(path=str(OLD_T3.relative_to(ROOT)), sha256=sha(OLD_T3)))


def generate():
    if OUT.exists(): raise FileExistsError(f'Completed/existing experiment preserved: {OUT}')
    protected = inventory()
    duplicates = duplicate_check()
    if duplicates['exact_matches']: raise RuntimeError('Reuse existing matching simulation before generating')
    build = json.loads((PREVIOUS / 'native/build.json').read_text())
    for path, key in ((ROOT / 'native/model.cpp', 'native_source_sha256'),
                      (LIBRARY, 'loaded_library_sha256'), (PROBE, 'probe_sha256'),
                      (ROOT / 'issue27_probe.cpp', 'probe_source_sha256')):
        assert sha(path) == build[key], (path, key)
    OUT.mkdir(parents=True)
    for folder in ('raw', 'audio', 'executed_sources'): (OUT / folder).mkdir()
    write_json(OUT / 'protected_before.json', protected)
    write_json(OUT / 'duplicate_check.json', duplicates)
    config = dict(experiment_id=OUT.name, created_utc=datetime.now(timezone.utc).isoformat(),
                  cases=CASES, condition='B', duration_s=.2, native_dt_s=DT,
                  native_steps_per_case=2000000, audio_rate_Hz=50000,
                  controls_order=['epsilon_l', 'epsilon_r', 'ps', 'f0_l', 'f0_r'],
                  alpha_l_r=1.2e6, beta_l_r=1500., x0_cm=.02, D=.01,
                  initial_state=[0]*4, delay_history='all zero', filter_state='all zero',
                  decimator='Unchanged AudioDecimator: causal Butterworth16,15kHz; [199::200]',
                  observation='Existing read-only probe calls actual loaded bird_advance; stride200 native state snapshots',
                  source_sha256={p: sha(ROOT / p) for p in CORE},
                  loaded_library=str(LIBRARY.relative_to(ROOT)), probe=str(PROBE.relative_to(ROOT)),
                  probe_sha256=sha(PROBE), existing_build_record_sha256=sha(PREVIOUS / 'native/build.json'),
                  generation_code_sha256=sha(Path(__file__)),
                  versions={p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'matplotlib', 'SciencePlots')},
                  git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  requested_physics_cases=8, learning_runs=0, additional_search=0, target_replacement=False)
    write_json(OUT / 'config.json', config)
    (OUT / 'PLAN.md').write_text('''# 右ε拡張の物理診断・事前計画

2026-11-30 JST。指定C1–C8のみ各0.20秒計算する。強化学習・追加探索・Target確定・commit/pushは行わない。
既存Target・物理モデル・学習環境・学習成果を保持。保存先はCase B target_diagnostics内の新実験ID。
初期4状態/遅延履歴/フィルタ0、dt1e-7、元AudioDecimatorを使用する。独立wrapperのみ右ε上限1.4e8と右f0=49000を許す。
既存probeは読み取り観測専用で、実ロードlibraryのbird_advanceだけが物理状態を進める。
全native stepでfinite/極値/統計/出力分解誤差を検査し、20block毎に実メモリの制御と固定係数を確認する。
native音圧、50kHz音声、50kHz左右状態/source/output/feedback、native全stepのblock統計を保存する。
持続proxy・左右変動proxy・entropy・PSDピーク数はissue27f_prepare.featuresをそのまま使用する。
周波数は末尾0.10秒の変位/速度のHann periodogram(10Hz bin)と自己相関で評価する。主ピークは各信号の最大PSDの10%以上、prominence1%以上。
周波数分解能10Hzを超える精度や単一f0の存在を仮定しない。音響倍音と右ラビア基本振動を区別する。
旧T3は保存NPZを読み取り比較し再計算しない。従来display_psdのBlackman-Harris24.576ms/75%overlapを維持する。
全9音共通の旧T3 full-band最大PSD基準、magma、[-40,0]dBを基本とし、上側飽和があれば共通上限を5dB刻みで拡張する。
集約比較図のみをplot_style.context()と46/30/29pt、4pt実線で作る。候補提案は左右の持続・周波数差・視覚的明瞭さと帯域化を総合判断する。
正式Targetは未確定のまま結果報告で終了する。
''')
    for relative in (*CORE, 'caseb_epsilon_diagnostics.py'):
        if relative.endswith('.so'): continue
        dest = OUT / 'executed_sources' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dest)
    ledger, all_coefficients, audio = [], {}, {}
    for name, controls in CASES.items():
        start = time.monotonic()
        ledger.append(dict(case=name, status='started', controls=controls.tolist(), native_steps=0))
        write_json(OUT / 'ledger.json', ledger)
        with DiagnosticCaseB('B') as model:
            model.reset(controls)
            initial = snapshot(model, reset=True)
            np.testing.assert_array_equal(model.controls, controls)
            decimator = AudioDecimator()
            assert np.count_nonzero(decimator.state) == 0
            native, samples, moments, states, coefficients, sounds = [], [], [], [], [], []
            for block in range(20):
                raw, stats, points = np.empty(100000), np.zeros(50), np.empty((500, 12))
                rc = probe().issue27_diagnostic_advance(
                    model.ptr, 100000, ct.cast(model.lib.bird_advance, ct.c_void_p),
                    model._pointer(raw), model._pointer(stats), model._pointer(points), 200)
                if rc: raise FloatingPointError(f'{name} block{block}: code{rc}, completed{stats[49]}')
                assert np.isfinite(raw).all() and np.isfinite(stats).all() and np.isfinite(points).all()
                assert stats[49] == 100000
                s = snapshot(model)
                np.testing.assert_array_equal([s[k] for k in ('epsilon_l','epsilon_r','ps_l','f0_l','f0_r')], controls)
                coefficients.append(s); states.append(s['state'])
                native.append(raw); samples.append(points); moments.append(stats)
                sounds.append(decimator.process(raw))
            v = dict(audio=np.concatenate(sounds), controls=controls,
                     physical_controls=np.tile(model.controls, (20, 1)),
                     native_pressure=np.concatenate(native), native_sample_rate=10000000,
                     diagnostic_samples=np.concatenate(samples), diagnostic_moments=np.array(moments),
                     diagnostic_channels=np.array(CHANNELS), diagnostic_sample_rate=50000,
                     state_end_blocks=np.array(states), motion_mean=np.array(moments)[:, :4],
                     motion_std=np.array(moments)[:, 12:16],
                     source_end_blocks=np.array([[s['source_l'], s['source_r']] for s in coefficients]),
                     filter_sos=decimator.sos, filter_final_state=decimator.state,
                     sample_rate=50000, duration_s=.2, model_condition='B')
            assert len(v['audio']) == 10000 and len(v['native_pressure']) == 2000000
            np.savez_compressed(OUT / f'raw/{name}.npz', **v)
            all_coefficients[name] = dict(initial=initial, blocks=coefficients)
            audio[name] = v['audio']
        ledger[-1].update(status='complete', native_steps=2000000,
                          elapsed_s=time.monotonic()-start, raw_sha256=sha(OUT / f'raw/{name}.npz'))
        write_json(OUT / 'native_coefficients.json', all_coefficients)
        write_json(OUT / 'ledger.json', ledger)
        print(json.dumps(ledger[-1]), flush=True)
    old = load(OLD_T3)['audio']
    gain = .95 / max(float(abs(a).max()) for a in (*audio.values(), old))
    for name, a in audio.items():
        wavfile.write(OUT / f'audio/{name}.wav', 50000, (a * gain).astype(np.float32))
    write_json(OUT / 'audio_settings.json', dict(format='IEEE float32 WAV', sample_rate_Hz=50000,
               shared_gain=gain, individual_normalization=False, peak_ceiling=.95,
               raw_audio='raw/C*.npz:audio is unscaled float64 physical model pressure',
               old_T3_audio='../../../3targets_3d4d/audio/T3_Target.wav (historical gain differs; use NPZ for comparison)'))


def frequency_features(x):
    """Measured spectra, plus an ACF descriptor; neither forces a unique f0."""
    tail = signal.detrend(np.asarray(x)[-5000:], type='linear')
    f, p = signal.periodogram(tail, fs=50000, window='hann', detrend=False, scaling='density')
    keep = (f >= 100) & (f <= 10000)
    q, fp = p[keep], f[keep]
    ix, _ = signal.find_peaks(q, prominence=q.max() * .01, distance=2)
    ix = ix[q[ix] >= q.max() * .1]
    ix = sorted(ix, key=lambda k: q[k], reverse=True)
    peaks = [dict(frequency_Hz=float(fp[k]), relative_power=float(q[k]/q.max())) for k in ix]
    ac = signal.correlate(tail, tail, mode='full', method='fft')[len(tail)-1:]
    ac /= max(ac[0], 1e-300)
    # The strongest local ACF maximum over 0.1–10ms is descriptive only.
    loc, _ = signal.find_peaks(ac[5:501])
    lag = int(loc[np.argmax(ac[5:501][loc])] + 5) if len(loc) else None
    return dict(dominant_Hz=float(fp[np.argmax(q)]), principal_peaks=peaks,
                strongest_acf_Hz=50000/lag if lag else None,
                strongest_acf_correlation=float(ac[lag]) if lag else None), f, p


def analyse():
    if (OUT / 'metrics.json').exists(): raise FileExistsError('Existing analysis preserved')
    rows, details, peak_rows, channels, blocks = [], {}, [], [], []
    for name in (*CASES, 'T3_existing'):
        v = load(OLD_T3 if name == 'T3_existing' else OUT / f'raw/{name}.npz')
        feat = features(v)
        a, points, moments = v['audio'], v['diagnostic_samples'], v['diagnostic_moments']
        per_channel, spectra = {}, {}
        for j, channel in enumerate(CHANNELS):
            source = a if channel == 'pi' else points[:, j]
            ff, freq, power = frequency_features(source)
            per_channel[channel] = ff
            spectra[channel] = power
            for rank, item in enumerate(ff['principal_peaks'], 1):
                peak_rows.append(dict(case=name, channel=channel, rank=rank, **item))
            tail = points[-1000:, j]
            channels.append(dict(case=name, channel=channel, tail_mean=float(tail.mean()),
                                 tail_std=float(tail.std()), tail_rms=float(np.sqrt(np.mean(tail**2))),
                                 native_min=float(moments[:, 24+j].min()), native_max=float(moments[:, 36+j].max())))
        decomposition_scale = max(float(abs(moments[:, 24:48]).max()), 1e-30)
        err = float(moments[:, 48].max())
        control = v['controls']
        row = dict(case=name, epsilon_l=control[0], epsilon_r=control[1], ps=control[2], f0_l=control[3], f0_r=control[4],
                   **feat, generated_silent=bool(abs(a).max() < 1e-10), all_finite=bool(all(np.isfinite(v[k]).all() for k in
                         ('audio', 'diagnostic_samples', 'diagnostic_moments', 'state_end_blocks'))),
                   source_output_decomposition_max_abs_error=err, decomposition_error_relative=err/decomposition_scale,
                   native_steps=int(moments[:,49].sum()),
                   left_linear_natural_Hz=float(np.sqrt(control[0])/(2*np.pi)),
                   right_linear_natural_Hz=float(np.sqrt(control[1])/(2*np.pi)))
        for channel in ('x_l', 'y_l', 'x_r', 'y_r', 'pi'):
            row[f'{channel}_dominant_Hz'] = per_channel[channel]['dominant_Hz']
            row[f'{channel}_principal_Hz'] = [p['frequency_Hz'] for p in per_channel[channel]['principal_peaks']]
        rows.append(row)
        details[name] = dict(metrics=row, frequency_channels=per_channel)
        for b, stats in enumerate(moments):
            record = dict(case=name, block=b, start_s=b*.01, end_s=(b+1)*.01,
                          decomposition_error=stats[48], native_steps=stats[49])
            for j, channel in enumerate(CHANNELS):
                for offset, metric in ((0,'mean'),(12,'std'),(24,'min'),(36,'max')):
                    record[channel+'_'+metric] = stats[offset+j]
            blocks.append(record)
        np.savez_compressed(OUT / f'raw/{name}_spectra.npz', frequency_Hz=freq, **spectra)
    write_json(OUT / 'metrics.json', details)
    write_csv(OUT / 'metrics.csv', rows)
    write_csv(OUT / 'frequency_peaks.csv', peak_rows)
    write_csv(OUT / 'source_statistics.csv', channels)
    write_csv(OUT / 'native_blocks.csv', blocks)
    print(json.dumps(rows, default=lambda x: x.tolist() if isinstance(x,np.ndarray) else x.item()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('generate', 'analyse'))
    args = parser.parse_args()
    generate() if args.stage == 'generate' else analyse()
