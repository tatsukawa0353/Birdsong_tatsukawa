"""Original Issue27 episode/observation/loss with isolated C3 input mapping."""
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
from .issue27g_env import CaseBEnv as PreviousCaseBEnv,episode
from .issue28_data import OUT,LOW,HIGH,target_path,target_data,indices
from .issue28_native import ConfiguredCaseB
from .issue16 import digest

class CaseBEnv(PreviousCaseBEnv):
    def __init__(self,target_name,dim,record_moments=False,progress_path=None):
        gate=json.loads((OUT/'preflight/gate.json').read_text())
        assert target_name=='C3' and gate['C3']['passed'] and gate['C3']['target_sha256']==digest(target_path(target_name))
        self.target_name=target_name;self.dim=dim;self.indices=indices(dim)
        target,controls=target_data(target_name)
        assert target.shape==(10000,) and np.isfinite(target).all()
        self.target_audio=target;self.fixed_controls=controls
        self.target_audio.setflags(write=False);self.fixed_controls.setflags(write=False)
        self.domain_low=LOW.copy();self.domain_high=HIGH.copy()
        self.loss_scale=max(float(abs(target).max()),1e-8);self.record_moments=record_moments
        self.action_space=gym.spaces.Box(-1,1,(dim,),np.float32)
        self.observation_space=gym.spaces.Box(-1,1,(8,),np.float32)
        self.model=ConfiguredCaseB();self.model.reset(controls)
        self.decision_steps=self.completed_episodes=self.failures=0
        self.native_blocks=self.native_blocks_completed=self.silent_episodes=self.nonvoiced_episodes=0
        self.integrated_s=self.integrated_completed_s=0.;self.done=True;self.native_checks=0
        self.best_candidate=None;self.best_values=None;self.last_info=None;self.last_values=None
        self.progress_path=Path(progress_path) if progress_path else None
        self.check()

    def step(self,action):
        result=super().step(action)
        if self.progress_path:
            temporary=self.progress_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(dict(completed_episodes=self.completed_episodes,
                native_blocks_completed=self.native_blocks_completed,failures=self.failures,
                last_J=self.last_info['weighted_loss'],last_controls=self.last_info['applied_controls'])))
            temporary.replace(self.progress_path)
        return result
