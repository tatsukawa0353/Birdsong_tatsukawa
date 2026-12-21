"""MAP8 long-budget/warmup study: frozen training and separate diagnostic inputs."""
import json
import os
from pathlib import Path
import numpy as np
from .result_paths import ROOT, resolve
from .issue30_data import (OUT as BASE, TARGETS, SEEDS, LOW, HIGH, CONFIG as OLD_CONFIG,
                           CORE as OLD_CORE, sha, wave_sha, read, target_data, target_path)

PURPOSE = ROOT / 'results/Phase1/CaseA/map_8targets_warmup_budget'
EXPERIMENT = 'warmup128_20261219_v1'
OUT = PURPOSE / 'experiments' / EXPERIMENT
PREVIOUS = ROOT / 'results/Phase1/CaseA/map_8targets_network_depth/experiments/depth128_20261218_v1'
WARMUPS = (16, 256, 1024)
BUDGET = 16384
HORIZONS = (4096, 8192, 16384)
CHUNK = 4096
CORE = tuple(dict.fromkeys(('issue32_data.py', 'issue32_training.py', 'issue32_prepare.py',
    'issue32_diagnostics.py', 'issue32_run.py', 'tests/test_issue32.py', *OLD_CORE,
    'issue31_training.py', 'issue31_data.py', 'issue24_data.py')))


def config(warmup):
    if warmup not in WARMUPS:
        raise ValueError('Unregistered warmup')
    return dict(OLD_CONFIG, episodes=BUDGET, warmup_episodes=warmup)


def folder(warmup, target, seed, output=OUT):
    if warmup not in WARMUPS or target not in TARGETS or seed not in SEEDS:
        raise ValueError('Unregistered run')
    return Path(output) / 'runs' / f'warmup_{warmup}' / target / f'seed_{seed}'


def atomic_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


write = atomic_write


def hashes():
    return {name: sha(ROOT / name) for name in CORE}


def inputs(manifest):
    from .model import LIBRARY
    assert manifest['source_sha256'] == hashes(), 'Frozen source changed'
    assert manifest['native_library_sha256'] == sha(LIBRARY)
    assert manifest['plan_sha256'] == sha(OUT / 'PLAN.md')
    assert manifest['settings'] == {str(w): config(w) for w in WARMUPS}
    assert all(sha(target_path(t)) == h for t, h in manifest['target_sha256'].items())
    return manifest


def ready():
    manifest = inputs(read(OUT / 'manifest.json'))
    assert manifest['preflight_passed']
    return manifest


def diagnostic_grid():
    """Fixed before learning; a union of exact points, never an adaptive scan."""
    slices = (49000., 100000., 700000.)
    coarse_e = np.arange(25000000., 50000001., 1000000.)
    coarse_p = np.arange(2500000., 4000001., 100000.)
    fine_e = np.arange(25000000., 30000001., 250000.)
    fine_p = np.arange(2500000., 2900001., 20000.)
    sensitivity_e = (25500000., 26000000., 26500000., 27000000., 28000000.)
    sensitivity_p = (2550000., 2600000., 2650000., 2700000., 2800000.)
    sensitivity_f = (49000., 49010., 49025., 49050., 49100., 49250., 49500., 50000.,
                     50500., 51000., 52000., 54000., 58000., 65000., 80000., 100000.,
                     200000., 400000., 700000., 800000.)
    points = {}
    def add(e, p, f, group):
        points.setdefault((float(e), float(p), float(f)), []).append(group)
    for f in slices:
        for e in coarse_e:
            for p in coarse_p:
                add(e, p, f, 'coarse')
        for e in fine_e:
            for p in fine_p:
                add(e, p, f, 'fine')
    for e in sensitivity_e:
        for p in sensitivity_p:
            for f in sensitivity_f:
                add(e, p, f, 'f0_sensitivity')
    rows = [dict(index=i, epsilon_l=e, ps=p, f0_l=f, groups=groups)
            for i, ((e, p, f), groups) in enumerate(sorted(points.items()))]
    return dict(slices=list(slices), coarse_e=coarse_e.tolist(), coarse_p=coarse_p.tolist(),
                fine_e=fine_e.tolist(), fine_p=fine_p.tolist(), sensitivity_e=list(sensitivity_e),
                sensitivity_p=list(sensitivity_p), sensitivity_f=list(sensitivity_f),
                unique_points=len(rows), points=rows, interpolation=False)
