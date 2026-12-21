"""E2 lower-force-bound study, with read-only E2 baseline."""
from pathlib import Path
import numpy as np
from .issue34_data import (ROOT, BASE, ISSUE32, OLD as ISSUE33, OUT as OLD, CORE as OLD_CORE,
    TARGETS, SEEDS, WARMUP, BUDGET, HORIZONS, target_path, target_data,
    sha, read, write, target_voice, schedule as e2_schedule, config as e2_config,
    row_score as e2_score)
from .issue33_data import LOW,HIGH,transform as original_transform,inverse as original_inverse

PURPOSE=ROOT/'results/Phase1/CaseA/map_8targets_fe_lower_bound'
OUT=PURPOSE/'experiments/e2_lower40000_20261221_v1'
CONDITIONS=('E2','E2-low')
NEW=('E2-low',)
LOW_FE=40000.
CORE=tuple(dict.fromkeys((*OLD_CORE,'issue35_data.py','issue35_training.py',
    'issue35_prepare.py','issue35_analysis.py','issue35_figures.py','issue35_run.py',
    'issue35_capacity.py')))


def schedule(condition,n):
    assert condition in CONDITIONS
    return e2_schedule('E2',n)


def config(condition):
    return dict(e2_config('E2'),f0_l_low=LOW_FE if condition=='E2-low' else float(LOW[2]),
                f0_l_high=float(HIGH[2]))


def folder(condition,target,seed,output=OUT):
    assert condition in CONDITIONS and target in TARGETS and seed in SEEDS
    if condition=='E2' and Path(output)==OUT:return OLD/'runs/E2'/target/f'seed_{seed}'
    return Path(output)/'runs'/condition/target/f'seed_{seed}'


def transform(action,condition):
    a=np.clip(np.asarray(action,dtype=np.float64),-1,1)
    c=original_transform(a,'D')
    if condition=='E2-low':
        f=LOW_FE*(HIGH[2]/LOW_FE)**((a[...,2]+1)/2)
        c[...,2]=np.where(a[...,2]==1,HIGH[2],f)
    return c


def inverse(controls,condition):
    c=np.asarray(controls,dtype=np.float64)
    a=original_inverse(c,'D')
    if condition=='E2-low':
        a[...,2]=2*np.log(c[...,3]/LOW_FE)/np.log(HIGH[2]/LOW_FE)-1
    return np.clip(a,-1,1)


def row_score(row,target,condition):return e2_score(row,target,'E2')


def hashes():return {name:sha(ROOT/name) for name in CORE}


def inputs(m):
    import inspect
    from stable_baselines3 import SAC
    from .model import LIBRARY
    assert m['source_sha256']==hashes()
    assert m['native_library_sha256']==sha(LIBRARY)
    assert m['installed_SAC_source_sha256']==sha(inspect.getfile(SAC))
    assert m['plan_sha256']==sha(OUT/'PLAN.md')
    assert m['settings']=={c:config(c) for c in CONDITIONS}
    assert all(sha(target_path(t))==h for t,h in m['target_sha256'].items())
    assert m['reuse_sha256']==sha(OUT/'reuse.json')
    return m


def ready():
    m=inputs(read(OUT/'manifest.json'))
    assert m['preflight_passed']
    return m
