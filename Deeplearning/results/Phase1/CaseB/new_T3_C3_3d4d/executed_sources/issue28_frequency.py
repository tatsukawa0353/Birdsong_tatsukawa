"""Endpoint motion, spectral families and repeatability from saved data only."""
import argparse
import json
import numpy as np
from .issue28_data import OUT,target_path
from .issue28_analysis import load,rows
from .caseb_epsilon_diagnostics import frequency_features
from .caseb_epsilon_audit import lag_correlation
from .issue27f_prepare import features
from .issue15_analysis import write_json
from .issue17_extension_data import write_csv


def analyse():
    if (OUT/'endpoint_frequencies.csv').exists():raise FileExistsError('Existing analysis preserved')
    target=load(target_path('C3'));target_period_hz=866.7918671752261
    # This descriptive reference was fitted in the saved C3 physical diagnosis.
    diagnosis=json.loads((target_path('C3').parent.parent/'frequency_evidence.json').read_text())
    target_period_hz=diagnosis['results']['C3']['l_displacement_peak_period']['local_period_fit_Hz']
    result=[];all_peaks=[]
    records=[dict(target='C3',dim=0,method='Target',seed=-1,role='Target')]+rows('endpoints.csv')
    for record in records:
        name='C3_Target' if record['role']=='Target' else f"C3_{record['dim']}D_{record['method']}_s{record['seed']}_{record['role']}"
        z=target if record['role']=='Target' else load(OUT/f'audit/{name}.npz')
        f=features(z);row={k:record[k] for k in ('target','dim','method','seed','role')}
        row.update(left_sustained_motion=f['left_motion_periodic_proxy'],right_sustained_motion=f['right_motion_periodic_proxy'],
                   own_peak_sustained=f['eligible'],spectral_entropy=f['spectral_entropy'],PSD_peak_count=f['spectral_peak_count'],
                   target_period_reference_Hz=target_period_hz,single_fundamental_assigned=False)
        for channel,x in [('x_l',z['diagnostic_samples'][:,0]),('y_l',z['diagnostic_samples'][:,1]),
                          ('x_r',z['diagnostic_samples'][:,2]),('y_r',z['diagnostic_samples'][:,3]),('audio',z['audio'])]:
            desc,_,_=frequency_features(x)
            sustained=f['eligible'] if channel=='audio' else f['left_motion_periodic_proxy'] if channel[-1]=='l' else f['right_motion_periodic_proxy']
            row[channel+'_maximum_PSD_Hz']=desc['dominant_Hz'] if sustained else None
            row[channel+'_principal_peaks_Hz']=json.dumps([p['frequency_Hz'] for p in desc['principal_peaks']]) if sustained else '[]'
            tail=np.asarray(x)[-5000:]
            row[channel+'_correlation_at_Target_period']=lag_correlation(tail,50000/target_period_hz) if tail.std()>1e-20 else None
            for rank,peak in enumerate(desc['principal_peaks'],1):
                all_peaks.append(dict(name=name,channel=channel,sustained_proxy=bool(sustained),rank=rank,**peak))
        result.append(row)
    write_csv(OUT/'endpoint_frequencies.csv',result);write_csv(OUT/'endpoint_frequency_peaks.csv',all_peaks)
    write_json(OUT/'frequency_settings.json',dict(native_reruns=0,window_s=.1,bin_spacing_Hz=10,window='hann',detrend='linear',
        principal_peak_minimum_relative_PSD=.1,prominence_relative_PSD=.01,minimum_peak_spacing_bins=2,
        target_period_reference_Hz=target_period_hz,reference_kind='Saved C3 displacement-derived common period; not epsilon-derived',
        non_sustained_state_maximum_reported=False,
        interpretation='Maximum PSD and other major peaks may be harmonics or coupled responses. No automatic independent fundamental or synchronization claim.'))
    print('Saved endpoint frequency diagnostics complete:',len(result),'records; native0',flush=True)


if __name__=='__main__':analyse()
