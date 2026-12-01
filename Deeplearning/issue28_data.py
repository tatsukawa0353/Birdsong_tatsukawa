"""Frozen C3 Target and isolated Issue28 3D/4D protocol."""
import json
from pathlib import Path
import numpy as np
from .result_paths import ROOT, resolve
from .issue16 import digest
from .issue19_data import pack, metric_row
from .issue23_data import chosen
from .issue27g_data import CONFIG, METHODS, SEEDS, DIMS

OUT=resolve(ROOT/'results/Phase1/CaseB/new_T3_C3_3d4d')
TARGET=resolve(ROOT/'results/Phase1/CaseB/target_diagnostics/epsilon_right_20261130/raw/C3.npz')
OLD=resolve(ROOT/'results/Phase1/CaseB/3targets_3d4d')
CONTROLS={'C3':np.array([3.5e7,1.2e8,2.5e6,49000.,49000.])}
LOW=np.array([2.5e7,2e7,2.5e6,49000.,49000.])
HIGH=np.array([5e7,1.4e8,4e6,800000.,1e7])
CORE=('issue28_data.py','issue28_native.py','issue28_env.py','issue28_training.py','issue28_prepare.py','tests/test_issue28.py',
      'issue27g_agent.py','issue27f_agent.py','issue27g_env.py','issue27g_native.py','issue27_probe.cpp',
      'issue27f_prepare.py','model.py','native/model.cpp','model_env.py','acoustics.py',
      'constant020_env.py','issue18_domain_env.py','issue14.py','issue19_data.py','issue23_data.py','issue22_data.py','issue25_agent.py')

def hashes():return {name:digest(ROOT/name) for name in CORE}

def target_path(target):
    if target!='C3':raise ValueError(target)
    return resolve(TARGET)

def target_data(target):
    with np.load(target_path(target)) as z:return z['audio'].copy(),z['controls'].copy()

def indices(dim):
    if dim not in DIMS:raise ValueError(dim)
    return [0,2,3] if dim==3 else [0,1,2,3]

def half_width(dim):return (HIGH[indices(dim)]-LOW[indices(dim)])/2

def folder(target,dim,method,seed,output=OUT):
    assert target=='C3' and dim in DIMS and method in METHODS and seed in SEEDS
    return Path(output)/'runs'/target/f'{dim}D'/method/f'seed_{seed}'

def ready(output=OUT):
    from .model import LIBRARY
    from .issue27g_native import PROBE
    m=json.loads((Path(output)/'manifest.json').read_text())
    assert m['preflight_passed'] and m['source_sha256']==hashes()
    assert m['native_library_sha256']==digest(LIBRARY) and m['probe_sha256']==digest(PROBE)
    assert m['plan_sha256']==digest(OUT/'PLAN.md')
    assert m['target_sha256']['C3']==digest(TARGET)
    return m

def save_values(path,values):np.savez_compressed(path,**values,sample_rate=50000,duration_s=.2,model_condition='B')

def save_checkpoint(path,agent,method,row):
    import torch
    env=agent.get_env().envs[0].unwrapped
    torch.save(dict(method=method,target='C3',dim=env.dim,policy=agent.policy.state_dict(),
        log_ent_coef=agent.log_ent_coef.detach().clone() if method=='SAC' else None,
        trial=row['episodes'],action=row['actions'][0],J=row['weighted_loss'],E_total=row['acoustic_error'],
        condition='B',target_sha256=digest(TARGET),
        format='Inference weights only; optimizer/Replay/rollout resume state not included'),Path(path))

def load_checkpoint(path,target,dim,method,seed):
    import torch
    from .issue28_env import CaseBEnv
    from .issue27g_agent import make_agent
    env=CaseBEnv(target,dim)
    try:agent=make_agent(method,seed,env,CONFIG,audited=False)
    finally:env.close()
    r=torch.load(path,map_location='cpu',weights_only=True)
    assert (r['target'],r['dim'],r['method'],r['condition'],r['target_sha256'])==('C3',dim,method,'B',digest(TARGET))
    agent.policy.load_state_dict(r['policy'])
    if method=='SAC':
        with torch.no_grad():agent.log_ent_coef.copy_(r['log_ent_coef'])
    return agent,r
