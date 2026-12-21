"""Case A MAP eight-target baseline; no goal conditioning or transfer."""
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from .result_paths import ROOT
from .issue22_data import OUT as BASE

OUT=ROOT/'results/Phase1/CaseA/map_8targets'
TARGETS={f'T{i+1}':np.array([e*1e6,3.5e7,p*1e6,49000.,49000.])
         for i,(e,p) in enumerate([(26,2.6),(28,3.2),(34,3.2),(39,4.),(40,3.6),(41,3.4),(47,3.3),(48,3.)])}
SEEDS=(0,1,2)
LOW=np.array([2.5e7,2.5e6,49000.]);HIGH=np.array([5e7,4e6,800000.])
CONFIG=dict(episodes=4096,eval_every_episodes=128,warmup_episodes=16,learning_rate=3e-4,
            gamma=1.,batch_size=32,buffer_size=50000,net_arch=[128,128],sac_ent_coef='auto_0.01',
            train_freq=1,gradient_steps=1,tau=.005,target_update_interval=1,target_entropy=-3.)
CORE=('issue30_data.py','issue30_env.py','issue30_training.py','issue30_prepare.py','tests/test_issue30.py',
      'issue22_data.py','issue21_training.py','issue19_data.py','issue18_domain_env.py','constant020_env.py',
      'model.py','model_env.py','native/model.cpp','acoustics.py','issue14.py','result_paths.py')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wave_sha(x):return hashlib.sha256(np.asarray(x,np.float64).tobytes()).hexdigest()
def read(p):
    p=Path(p)
    if p.suffix=='.gz':
        with gzip.open(p,'rt') as f:return json.load(f)
    return json.loads(p.read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def pack(p,x):Path(p).write_bytes(gzip.compress(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode(),mtime=0))
def hashes():return {n:sha(ROOT/n) for n in CORE}
def target_path(t):
    if t not in TARGETS:raise ValueError(t)
    return OUT/f'targets/{t}/target.npz'
def target_data(t):
    with np.load(target_path(t)) as z:return z['audio'].copy(),z['controls'].copy()
def folder(t,s,output=OUT):return Path(output)/'runs'/t/f'seed_{s}'
def inputs(m):
    from .model import LIBRARY
    assert m['source_sha256']==hashes()
    assert m['native_library_sha256']==sha(LIBRARY)
    assert m['plan_sha256']==sha(OUT/'PLAN.md')
    assert all(sha(target_path(t))==h for t,h in m['target_sha256'].items())
    return m
def ready():
    m=read(OUT/'manifest.json');assert m['preflight_passed'];return inputs(m)
