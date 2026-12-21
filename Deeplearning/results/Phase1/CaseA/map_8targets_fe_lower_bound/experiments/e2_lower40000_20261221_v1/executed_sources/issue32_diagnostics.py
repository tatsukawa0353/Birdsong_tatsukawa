"""T1 diagnostic points and old-data reuse; never supplies experiences to SAC."""
from pathlib import Path
import time
import numpy as np
from .issue32_data import ROOT, OUT, BASE, PREVIOUS, read, write, sha, ready, target_data, diagnostic_grid


def controls_of(path):
    with np.load(path) as z:
        if 'controls' in z:
            controls = z['controls']
        elif 'physical_controls' in z:
            values = z['physical_controls']
            controls = values[0] if values.ndim == 2 else values
            if values.ndim == 2:
                assert np.all(values == controls)
        else:
            return None
        return tuple(float(x) for x in controls)


def catalogue():
    """Known matching .20s Case A archives; old errors of other targets are not reused."""
    candidates = sorted(set(BASE.glob('targets/*/target.npz')) | set(BASE.glob('runs/**/*.npz'))
                        | set(PREVIOUS.glob('runs/**/*.npz')))
    mapping, files = {}, []
    for path in candidates:
        controls = controls_of(path)
        if controls is None:
            continue
        assert controls[1] == 35000000. and controls[4] == 49000.
        item = dict(path=str(path.relative_to(ROOT)), sha256=sha(path), controls=list(controls))
        files.append(item)
        mapping.setdefault(controls, item)
    grid = diagnostic_grid()
    reused = []
    for row in grid['points']:
        key = (row['epsilon_l'], 35000000., row['ps'], row['f0_l'], 49000.)
        if key in mapping:
            reused.append(dict(index=row['index'], **mapping[key]))
    write(OUT / 'diagnostics/existing_wave_catalogue.json', dict(files=files, reused_grid_points=reused,
        note='Only exact controls under the verified Issue30/31 Case A physics. Other-target acoustic errors are recomputed against saved T1. Historical incompatible/no-wave MAP values are not substituted.'))
    return reused


def measure_saved(wave, controls):
    from .acoustics import distance
    target, _ = target_data('T1')
    peak = max(float(abs(target).max()), 1e-8)
    components = distance(target, wave, 50000, scale=peak)
    ratio = float(np.std(wave[-1000:]) / peak)
    return dict(acoustic_error=components['total'], weighted_loss=.75 * components['log_spectral'] + .25 * components['envelope'],
                acoustic_components=components, sustained_voiced=ratio > .05,
                late_ac_rms_over_target_peak=ratio, failed=False, physical_controls=list(controls))


def map_batch(indices):
    import torch
    torch.set_num_threads(1)
    from .issue30_env import MapTargetEnv
    from .constant020_env import episode, account
    ready()
    points = read(OUT / 'diagnostics/grid.json')['points']
    reuse = {r['index']: r for r in read(OUT / 'diagnostics/existing_wave_catalogue.json')['reused_grid_points']}
    env = MapTargetEnv('T1')
    records = []
    tick = time.perf_counter()
    try:
        for i in indices:
            dest = OUT / f'diagnostics/points/{i:05d}.json'
            if dest.exists():
                old = read(dest)
                assert old['point'] == points[i]
                records.append(old)
                continue
            p = points[i]
            c = np.array([p['epsilon_l'], 35000000., p['ps'], p['f0_l'], 49000.])
            before = account(env, 0)
            if i in reuse:
                src = ROOT / reuse[i]['path']
                assert sha(src) == reuse[i]['sha256']
                with np.load(src) as z:
                    wave = z['audio'].copy()
                metrics = measure_saved(wave, c)
                source = reuse[i]
            else:
                metrics, values = episode(env, action=env.encode(c))
                wave = values['audio']
                source = None
                raw = OUT / f'diagnostics/audio/{i:05d}.npz'
                raw.parent.mkdir(parents=True, exist_ok=True)
                with raw.open('xb') as stream:
                    np.savez_compressed(stream, audio=wave, controls=c, rate=50000, duration_s=.2)
            after = account(env, 0)
            record = dict(point=p, metrics=metrics, source=source, new_physical_sounds=0 if source else 1,
                native_steps_attempted=after['native_steps_attempted'] - before['native_steps_attempted'],
                native_steps_completed=after['native_steps_completed'] - before['native_steps_completed'],
                raw_wave=source if source else dict(path=str(raw.relative_to(ROOT)), sha256=sha(raw)),
                wave_sha256=__import__('hashlib').sha256(np.asarray(wave, np.float64).tobytes()).hexdigest())
            write(dest, record)
            records.append(record)
        return dict(kind='map', points=len(records), new_sounds=sum(r['new_physical_sounds'] for r in records),
                    wall_s=time.perf_counter() - tick)
    finally:
        env.close()
