"""Frozen, independent SAC depth comparison on the saved Case A MAP8 targets."""
from pathlib import Path
from .result_paths import ROOT, resolve
from .issue30_data import (OUT as BASE, TARGETS, SEEDS, LOW, HIGH, CONFIG as BASE_CONFIG,
                           CORE as BASE_CORE, sha, wave_sha, read, write, pack,
                           target_data, target_path)

PURPOSE = ROOT / 'results/Phase1/CaseA/map_8targets_network_depth'
EXPERIMENT = 'depth128_20261218_v1'
OUT = PURPOSE / 'experiments' / EXPERIMENT
DEPTHS = (2, 3, 4)
NEW_DEPTHS = (3, 4)
CONFIG = dict(BASE_CONFIG)
CORE = tuple(dict.fromkeys(('issue31_data.py', 'issue31_training.py', 'issue31_prepare.py',
                           'tests/test_issue31.py', *BASE_CORE)))


def config(depth):
    if depth not in DEPTHS:
        raise ValueError('Unregistered depth')
    return dict(CONFIG, net_arch=[128] * depth)


def hashes():
    return {name: sha(ROOT / name) for name in CORE}


def folder(depth, target, seed, output=OUT):
    if depth not in DEPTHS or target not in TARGETS or seed not in SEEDS:
        raise ValueError('Unregistered depth/target/seed')
    if depth == 2:
        return resolve(BASE / 'runs' / target / f'seed_{seed}')
    return Path(output) / 'runs' / f'depth_{depth}' / target / f'seed_{seed}'


def inputs(manifest):
    from .model import LIBRARY
    assert manifest['source_sha256'] == hashes(), 'Frozen source changed'
    assert manifest['native_library_sha256'] == sha(LIBRARY)
    assert manifest['plan_sha256'] == sha(OUT / 'PLAN.md')
    assert manifest['settings_by_depth'] == {str(d): config(d) for d in DEPTHS}
    assert all(sha(target_path(t)) == h for t, h in manifest['target_sha256'].items())
    return manifest


def ready():
    manifest = inputs(read(OUT / 'manifest.json'))
    assert manifest['preflight_passed']
    return manifest
