"""Issue28 input bounds only; advance the original loaded native library."""
import ctypes as ct
import numpy as np
from .model import BirdModel,vector
from .model_env import AudioDecimator
from .issue28_data import LOW,HIGH
from .issue27g_native import probe,snapshot,PROBE,CHANNELS

class ConfiguredCaseB(BirdModel):
    right_f0=49000.
    def __init__(self):super().__init__('B')
    def _controls(self,controls):
        c=vector(controls,5).copy()
        if np.any(c<LOW) or np.any(c>HIGH) or c[4]!=self.right_f0:
            raise ValueError('Outside Issue28 bounds or fixed right force')
        return c

def render(controls,*,detailed=False):
    with ConfiguredCaseB() as model:
        model.reset(controls);initial=snapshot(model,reset=True)
        decimator=AudioDecimator();audio=[];means=[];stds=[];states=[];contributions=[];samples=[];moments=[]
        for _ in range(20):
            if detailed:
                raw=np.empty(100000);stats=np.zeros(50);points=np.empty((500,12))
                rc=probe().issue27_diagnostic_advance(model.ptr,100000,ct.cast(model.lib.bird_advance,ct.c_void_p),
                    model._pointer(raw),model._pointer(stats),model._pointer(points),200)
                if rc:raise FloatingPointError(f'Diagnostic native failure:{rc},completed={stats[49]}')
                samples.append(points.copy());moments.append(stats.copy());means.append(stats[:4]);stds.append(stats[12:16])
            else:
                raw,stats=model.advance(.01,return_moments=True);means.append(stats['mean']);stds.append(stats['std'])
            audio.append(decimator.process(raw));s=snapshot(model);states.append(s['state']);contributions.append([s['source_l'],s['source_r']])
        values=dict(audio=np.concatenate(audio),controls=model.controls.copy(),physical_controls=np.tile(model.controls,(20,1)),
            state_end_blocks=np.array(states),motion_mean=np.array(means),motion_std=np.array(stds),source_end_blocks=np.array(contributions))
        if detailed:values.update(diagnostic_samples=np.concatenate(samples),diagnostic_moments=np.array(moments),
                                  diagnostic_channels=np.array(CHANNELS),diagnostic_sample_rate=50000)
        return values,initial
