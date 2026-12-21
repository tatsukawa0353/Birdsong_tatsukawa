"""Frozen factorial study inputs and read-only baseline references."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from .issue32_data import (ROOT, BASE, PREVIOUS, OUT as OLD, TARGETS, SEEDS,
    LOW, HIGH, CORE as OLD_CORE, read, write, sha, target_data, target_path)
from .issue30_data import CONFIG

PURPOSE = ROOT / 'results/Phase1/CaseA/map_8targets_action_mapping_voicing'
OUT = PURPOSE / 'experiments/mapping_voice_20261219_v1'
CONDITIONS = ('A', 'B', 'C', 'D')
NEW = CONDITIONS[1:]
WARMUP = 256
BUDGET = 4096
HORIZONS = (4096,)
BETA = .2
CORE = tuple(dict.fromkeys((*OLD_CORE, 'issue33_data.py', 'issue33_training.py',
    'issue33_prepare.py', 'issue33_analysis.py', 'issue33_figures.py', 'issue33_run.py',
    'issue30_features.py', 'issue30_analysis.py', 'issue32_analysis.py',
    'issue31_figures.py', 'issue31_spectrograms.py', 'plot_style.py', 'acoustic_views.py')))


def config(condition):
    assert condition in CONDITIONS
    return dict(CONFIG, warmup_episodes=WARMUP, mapping='log' if condition in 'BD' else 'linear',
                voice_beta=BETA if condition in 'CD' else 0.)


def folder(condition, target, seed, output=OUT):
    assert condition in CONDITIONS and target in TARGETS and seed in SEEDS
    if condition == 'A':
        return OLD / 'runs/warmup_256' / target / f'seed_{seed}'
    return Path(output) / 'runs' / condition / target / f'seed_{seed}'


def hashes():
    return {name: sha(ROOT/name) for name in CORE}


def voice(audio, scale, failed=False):
    return bool(not failed and np.std(np.asarray(audio)[-1000:])/max(scale, 1e-8) > .05)


@lru_cache(maxsize=8)
def target_voice(target):
    wave, _ = target_data(target)
    return voice(wave, float(np.max(np.abs(wave))))


def transform(action, condition):
    a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
    c = LOW + (a+1)/2*(HIGH-LOW)
    if condition in 'BD':
        f = LOW[2]*(HIGH[2]/LOW[2])**((a[..., 2]+1)/2)
        c[..., 2] = np.where(a[..., 2]==1, HIGH[2], f)
    return c


def inverse(controls, condition):
    c = np.asarray(controls, dtype=np.float64)[..., [0,2,3]]
    a = 2*(c-LOW)/(HIGH-LOW)-1
    if condition in 'BD':
        a[..., 2] = 2*np.log(c[..., 2]/LOW[2])/np.log(HIGH[2]/LOW[2])-1
    return np.clip(a,-1,1)


def score(spec, env, target_voiced, generated_voiced, failed, condition):
    j0 = 1e6 if failed else .75*spec+.25*env
    mismatch = int(bool(target_voiced) != bool(generated_voiced))
    jbeta = j0 if failed else j0+BETA*mismatch
    return dict(J0=j0, J_beta=jbeta, P_voice=mismatch,
                J=jbeta if condition in 'CD' else j0)


def row_score(row, target, condition):
    c = row['acoustic_components']
    return score(c['log_spectral'], c['envelope'], target_voice(target),
                 row['sustained_voiced'], row['failed'], condition)


def inputs(manifest):
    from .model import LIBRARY
    assert manifest['source_sha256']==hashes()
    assert manifest['native_library_sha256']==sha(LIBRARY)
    assert manifest['plan_sha256']==sha(OUT/'PLAN.md')
    assert manifest['settings']=={c:config(c) for c in CONDITIONS}
    assert all(sha(target_path(t))==h for t,h in manifest['target_sha256'].items())
    assert sha(OUT/'critic_pool.json.gz')==manifest['pool_sha256']
    return manifest


def ready():
    m = inputs(read(OUT/'manifest.json'))
    assert m['preflight_passed']
    return m
