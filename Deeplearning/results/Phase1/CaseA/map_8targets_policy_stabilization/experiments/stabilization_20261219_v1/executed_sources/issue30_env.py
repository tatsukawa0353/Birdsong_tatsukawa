"""Replace Target inputs; preserve completed wave before SB3's auto-reset."""
import numpy as np
from .issue22_data import SumOneEnv,coefficients
from .issue18_domain_env import DomainEnv
from .issue30_data import target_data


class MapTargetEnv(SumOneEnv):
    def __init__(self,target,*,diagnostic_inputs=None):
        self.target_id=target
        wave,controls=target_data(target) if diagnostic_inputs is None else diagnostic_inputs
        self.spectral_weight,self.envelope_coefficient=coefficients(.75)
        # Target controls are used only for fixed RIGHT protocol constants and
        # existing parameter-error diagnostics. Decode overwrites ALL3 learned
        # coordinates; observations are unchanged and contain no goal features.
        DomainEnv.__init__(self,(0,2,3),wave,controls,envelope_weight=1.,f0_high=800000.)

    def step(self,action):
        result=super().step(action)
        # A save-only observer. SB3 auto-resets this one-action environment
        # before callbacks; retain copies without changing physics/return/state.
        self.last_values=dict(audio=np.concatenate(self.audio).copy(),
                              physical_controls=np.asarray(self.applied_control_history).copy(),
                              actions=np.asarray(self.actions).copy())
        return result
