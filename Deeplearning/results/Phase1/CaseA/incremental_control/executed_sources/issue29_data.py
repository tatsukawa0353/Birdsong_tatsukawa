"""Frozen conditions and read-only inputs for sequential incremental control."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from .result_paths import ROOT
from .issue22_data import TARGET

OUT = ROOT / 'results/Phase1/CaseA/incremental_control'
PRIOR = ROOT / 'results/Phase1/CaseA/exploration_strategy'
IDS = ('A1', 'A2', 'B1', 'B2')
SEEDS = (0, 1, 2)
HORIZON = 64
DELTA = np.array([625000., 37500., 250000.])
LOW = np.array([2.5e7, 2.5e6, 49000.])
EXPECTED_CONTROLS_AUDIT_ONLY = np.array([4.1e7, 3.5e7, 3.4e6, 3e5, 49000.])
CONFIG = dict(experiment_id='issue29_incremental_v1_20261201', steps=4096,
              horizon=64, eval_every=512, net_arch=[128, 128], learning_rate=3e-4,
              gamma=1., batch_size=32, buffer_size=50000, learning_starts=16,
              train_freq=1, gradient_steps=1, tau=.005, target_update_interval=1,
              ent_coef='auto_0.01', target_entropy=-3., device='cpu', torch_threads=1)
CORE = ('issue29_data.py', 'issue29_env.py', 'issue29_agent.py', 'issue29_training.py',
        'issue29_prepare.py', 'tests/test_issue29.py', 'model.py', 'native/model.cpp',
        'model_env.py', 'acoustics.py', 'constant020_env.py', 'issue14.py',
        'issue25_agent.py', 'issue24_agent.py', 'issue27_native.py',
        'issue27_data.py', 'issue27_probe.cpp', 'result_paths.py')


def high(condition):
    if condition not in IDS:
        raise ValueError(condition)
    return np.array([5e7, 4e6, 800000. if condition.endswith('1') else 1e7])


def initial_pool(seed, n=64):
    # Pre-generated independently from Python/NumPy/Torch learner RNGs.
    return np.random.default_rng(290026 + int(seed)).uniform(-1., 1., (n, 3))


def from_normalized(values, condition):
    return LOW + (np.asarray(values, np.float64) + 1.) * .5 * (high(condition) - LOW)


def fixed_start(condition, kind='mid'):
    c = (LOW + high(condition)) / 2
    if kind in ('low', 'high'):
        c[2] = LOW[2] + (.1 if kind == 'low' else .9) * (high(condition)[2] - LOW[2])
    elif kind == 'common':
        if not condition.endswith('2'):
            raise ValueError('Common physical start is supplemental for wide conditions')
        c[2] = (LOW[2] + high('A1')[2]) / 2
    elif kind != 'mid':
        raise ValueError(kind)
    return c


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(array):
    return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + '\n')


def pack(path, data):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    Path(path).write_bytes(gzip.compress(raw, mtime=0))


def read(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as f:
            return json.load(f)
    return json.loads(path.read_text())


def target_audio():
    # Learners receive only the waveform, never its generating controls.
    with np.load(TARGET) as z:
        return z['target'].copy()


def hashes():
    return {name: sha(ROOT / name) for name in CORE}


def folder(condition, seed, output=OUT):
    if condition not in IDS:
        raise ValueError(condition)
    return Path(output) / 'runs' / condition / f'seed_{seed}'


def check_inputs(m):
    from .model import LIBRARY
    from .issue27_native import PROBE
    assert m['source_sha256'] == hashes()
    assert m['target_sha256'] == sha(TARGET)
    assert m['native_library_sha256'] == sha(LIBRARY) and m['probe_sha256'] == sha(PROBE)
    assert m['plan_sha256'] == sha(OUT / 'PLAN.md')
    return m


def ready(output=OUT):
    m = read(Path(output) / 'manifest.json')
    assert m['preflight_passed']
    return check_inputs(m)
