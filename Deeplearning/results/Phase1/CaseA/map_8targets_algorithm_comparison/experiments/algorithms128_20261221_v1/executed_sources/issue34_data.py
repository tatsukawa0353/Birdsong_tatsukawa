"""Policy stabilization experiment with exact, immutable Issue33 prefixes."""
from pathlib import Path
from .issue33_data import (ROOT, BASE, OLD as ISSUE32, OUT as OLD, CORE as OLD_CORE,
    TARGETS, SEEDS, WARMUP, BUDGET, HORIZONS, target_path, target_data,
    sha, read, write, target_voice, config as old_config, row_score as old_score,
    transform as old_transform, inverse as old_inverse)

PURPOSE = ROOT/'results/Phase1/CaseA/map_8targets_policy_stabilization'
OUT = PURPOSE/'experiments/stabilization_20261219_v1'
CONDITIONS = ('D','E1','E2','L1','L2')
NEW = CONDITIONS[1:]
PREFIX = 2048
RAMP_END = 3072
LR = 3e-4
END = {'D':(-3., LR), 'E1':(-4.5, LR), 'E2':(-6., LR), 'L1':(-3., 1e-4), 'L2':(-3., 3e-5)}
CORE = tuple(dict.fromkeys((*OLD_CORE, 'issue34_data.py','issue34_training.py',
    'issue34_prepare.py','issue34_analysis.py','issue34_figures.py','issue34_run.py')))


def schedule(condition,n):
    entropy,lr=END[condition]
    w=min(1.,max(0.,(n-PREFIX)/(RAMP_END-PREFIX)))
    # Return exact registered endpoints at boundaries.
    return dict(target_entropy=entropy if w==1 else -3.+w*(entropy+3.),
        actor_lr=lr if w==1 else LR+w*(lr-LR),critic_lr=LR,entropy_lr=LR)


def config(condition):
    return dict(old_config('D'),schedule=dict(start=PREFIX,end=RAMP_END,final=schedule(condition,BUDGET)))


def folder(condition,target,seed,output=OUT):
    assert condition in CONDITIONS and target in TARGETS and seed in SEEDS
    if condition=='D' and Path(output)==OUT:return OLD/'runs/D'/target/f'seed_{seed}'
    return Path(output)/'runs'/condition/target/f'seed_{seed}'


def prefix_path(target,seed):
    return folder('D',target,seed)/'restart/state_02048.pt'


def hashes():
    return {name:sha(ROOT/name) for name in CORE}


def inputs(m):
    from .model import LIBRARY
    assert m['source_sha256']==hashes()
    assert m['native_library_sha256']==sha(LIBRARY)
    assert m['plan_sha256']==sha(OUT/'PLAN.md')
    assert m['settings']=={c:config(c) for c in CONDITIONS}
    assert all(sha(target_path(t))==h for t,h in m['target_sha256'].items())
    assert m['prefix_inventory_sha256']==sha(OUT/'prefix_inventory.json')
    assert m['old_pool_sha256']==sha(OLD/'critic_pool.json.gz')
    import inspect
    from stable_baselines3 import SAC
    assert m['installed_SAC_source_sha256']==sha(inspect.getfile(SAC))
    return m


def ready():
    m=inputs(read(OUT/'manifest.json'))
    assert m['preflight_passed']
    return m


def row_score(row,target,condition):return old_score(row,target,'D')
def transform(action,condition):return old_transform(action,'D')
def inverse(controls,condition):return old_inverse(controls,'D')
