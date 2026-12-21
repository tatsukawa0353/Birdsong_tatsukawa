"""MAP8 algorithm comparison with exact read-only SAC references."""
from pathlib import Path
from .issue34_data import (ROOT,BASE,ISSUE32,OLD as ISSUE33,OUT as OLD,CORE as OLD_CORE,
    TARGETS,SEEDS,WARMUP,BUDGET,HORIZONS,target_path,target_data,sha,read,write,
    config as sac_config,row_score as sac_score,transform as sac_transform,inverse as sac_inverse)

PURPOSE=ROOT/'results/Phase1/CaseA/map_8targets_algorithm_comparison'
OUT=PURPOSE/'experiments/algorithms128_20261221_v1'
CONDITIONS=('D','E2','TD3','PPO')
NEW=('TD3','PPO')
LR=3e-4
CORE=tuple(dict.fromkeys((*OLD_CORE,'issue27g_agent.py','issue27f_agent.py','issue25_agent.py',
    'issue36_data.py','issue36_training.py','issue36_prepare.py','issue36_analysis.py',
    'issue36_figures.py','issue36_run.py','issue36_capacity.py')))


def config(c):
    if c in ('D','E2'):return sac_config(c)
    common=dict(episodes=4096,eval_every_episodes=128,learning_rate=LR,gamma=1.,batch_size=32,
        mapping='log',voice_beta=.2,f0_l_range=[49000.,800000.],activation='ReLU')
    if c=='TD3':
        return dict(common,net_arch=[128,128],warmup_episodes=256,buffer_size=50000,
            train_freq=1,gradient_steps=1,policy_delay=2,tau=.005,target_policy_noise=.2,target_noise_clip=.5,action_noise_std=.1)
    if c=='PPO':
        return dict(common,net_arch=dict(pi=[128,128],vf=[128,128]),warmup_episodes=0,
            n_steps=128,n_epochs=10,clip_range=.2,gae_lambda=.95,ent_coef=0.,vf_coef=.5,
            normalize_advantage=True,max_grad_norm=.5,target_kl=None)
    raise ValueError(c)


def folder(c,t,s,output=OUT):
    assert c in CONDITIONS and t in TARGETS and s in SEEDS
    if c in ('D','E2'):
        assert Path(output)==OUT
        return (ISSUE33 if c=='D' else OLD)/'runs'/c/t/f'seed_{s}'
    return Path(output)/'runs'/c/t/f'seed_{s}'


def row_score(row,t,c):return sac_score(row,t,'E2')
def transform(action,c):return sac_transform(action,'E2')
def inverse(controls,c):return sac_inverse(controls,'E2')
def hashes():return {n:sha(ROOT/n) for n in CORE}


def installed_hashes():
    import inspect
    from stable_baselines3 import PPO,TD3
    from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
    from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm
    from stable_baselines3.common.buffers import ReplayBuffer,RolloutBuffer
    return {cls.__name__:sha(inspect.getfile(cls)) for cls in (PPO,TD3,OnPolicyAlgorithm,OffPolicyAlgorithm,ReplayBuffer,RolloutBuffer)}


def inputs(m):
    from .model import LIBRARY
    assert m['source_sha256']==hashes() and m['native_library_sha256']==sha(LIBRARY)
    assert m['installed_SB3_sha256']==installed_hashes()
    assert m['plan_sha256']==sha(OUT/'PLAN.md')
    assert m['settings']=={c:config(c) for c in CONDITIONS}
    assert all(sha(target_path(t))==h for t,h in m['target_sha256'].items())
    assert m['reuse_sha256']==sha(OUT/'reuse.json')
    return m


def ready():
    m=inputs(read(OUT/'manifest.json'));assert m['preflight_passed'];return m
