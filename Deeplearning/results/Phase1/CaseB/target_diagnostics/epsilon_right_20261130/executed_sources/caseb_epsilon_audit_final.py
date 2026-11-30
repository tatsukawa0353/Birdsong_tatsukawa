"""Saved-data verification and frequency evidence; never advances a model."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from scipy import signal, optimize
from scipy.io import wavfile

from .caseb_epsilon_diagnostics import (ROOT, OUT, CASES, CORE, OLD_T3, PROBE,
    load, sha, write_json, write_csv, features, AudioDecimator)


def lag_correlation(x, lag):
    index = np.arange(len(x)-int(np.ceil(lag)))
    return float(np.corrcoef(x[index], np.interp(index+lag, np.arange(len(x)), x))[0,1])


def frequency_evidence():
    """Repeatability and weak subharmonics supplement dominant spectral peaks."""
    if (OUT/'frequency_evidence.json').exists(): raise FileExistsError('Existing evidence preserved')
    results, weak_peaks, window_rows = {}, [], []
    metrics=json.loads((OUT/'metrics.json').read_text())
    for name in (*CASES,'T3_existing'):
        data=load(OLD_T3 if name=='T3_existing' else OUT/f'raw/{name}.npz')
        series={k:data['diagnostic_samples'][-5000:,j] for j,k in enumerate(('x_l','y_l','x_r','y_r'))}
        series['audio']=data['audio'][-5000:]
        # Each candidate comes from a measured displacement peak, not epsilon.
        bases={side:metrics[name]['frequency_channels'][f'x_{side}']['dominant_Hz'] for side in ('l','r')}
        evidence={}
        for label,base in bases.items():
            opt=optimize.minimize_scalar(lambda hz:-lag_correlation(series['x_'+label],50000/hz),
                                        bounds=(base-10,base+10),method='bounded')
            hz=float(opt.x)
            evidence[label+'_displacement_peak_period']=dict(measured_bin_Hz=base,local_period_fit_Hz=hz,
                            correlation={k:lag_correlation(v,50000/hz) for k,v in series.items()})
        results[name]=evidence
        for ch,x in series.items():
            f,p=signal.periodogram(signal.detrend(x),fs=50000,window='hann',detrend=False)
            peaks,_=signal.find_peaks(p,prominence=p.max()*.0001,distance=2)
            peaks=peaks[(f[peaks]>=100)&(f[peaks]<=10000)&(p[peaks]>=p.max()*.0001)]
            for index in peaks:
                weak_peaks.append(dict(case=name,channel=ch,frequency_Hz=f[index],
                                       db_below_channel_max=10*np.log10(p[index]/p.max())))
            for start in (0,1250,2500):
                segment=x[start:start+2500]
                ff,pp=signal.periodogram(signal.detrend(segment),fs=50000,window='hann',detrend=False)
                keep=(ff>=100)&(ff<=10000)
                window_rows.append(dict(case=name,channel=ch,start_s=.1+start/50000,end_s=.15+start/50000,
                                        bin_spacing_Hz=20,dominant_Hz=ff[keep][np.argmax(pp[keep])]))
    write_json(OUT/'frequency_evidence.json',dict(
        interpretation='Local repeat correlations are descriptors, not a proof of fundamental frequency or oscillator independence.',
        local_fit='Maximize equal-segment Pearson correlation with linearly interpolated delay in +/-10Hz around measured displacement peak. No physical recalculation.',
        results=results))
    write_csv(OUT/'weak_frequency_peaks.csv',weak_peaks)
    write_csv(OUT/'frequency_windows.csv',window_rows)


def audit():
    config=json.loads((OUT/'config.json').read_text())
    coefficients=json.loads((OUT/'native_coefficients.json').read_text())
    ledger=json.loads((OUT/'ledger.json').read_text())
    metrics=json.loads((OUT/'metrics.json').read_text())
    settings=json.loads((OUT/'figures/display_settings.json').read_text())
    gain=json.loads((OUT/'audio_settings.json').read_text())['shared_gain']
    assert len(ledger)==8 and [r['case'] for r in ledger]==list(CASES)
    assert sum(r['native_steps'] for r in ledger)==16000000
    assert config['learning_runs']==config['additional_search']==0
    assert not config['target_replacement']
    assert config['probe_sha256']==sha(PROBE)
    assert sha(OUT/'executed_sources/caseb_epsilon_diagnostics.py')==config['generation_code_sha256']
    for path,expected in config['source_sha256'].items():assert sha(ROOT/path)==expected,path
    cases={}
    for name,c in CASES.items():
        v=load(OUT/f'raw/{name}.npz')
        assert sha(OUT/f'raw/{name}.npz')==next(r['raw_sha256'] for r in ledger if r['case']==name)
        np.testing.assert_array_equal(v['controls'],c)
        np.testing.assert_array_equal(v['physical_controls'],np.tile(c,(20,1)))
        assert v['native_pressure'].shape==(2000000,)
        assert v['diagnostic_samples'].shape==(10000,12)
        for key in ('audio','native_pressure','diagnostic_samples','diagnostic_moments','state_end_blocks'):
            assert np.isfinite(v[key]).all(),(name,key)
        initial=coefficients[name]['initial']
        assert initial['state']==[0]*6 and initial['history_max_abs']==0 and initial['next_delayed_pi']==0
        for block in coefficients[name]['blocks']:
            np.testing.assert_array_equal([block[k] for k in ('epsilon_l','epsilon_r','ps_l','f0_l','f0_r')],c)
            assert block['ps_r']==c[2] and block['alpha_l']==block['alpha_r']==1.2e6
            assert block['beta_l']==block['beta_r']==1500
            assert block['x0_l']==block['x0_r']==.02 and block['D_l']==block['D_r']==.01
            assert block['dt']==1e-7 and block['gamma']==.9
        np.testing.assert_array_equal(v['diagnostic_samples'][:,-1],v['native_pressure'][199::200])
        decimator=AudioDecimator()
        rebuilt=np.concatenate([decimator.process(chunk) for chunk in v['native_pressure'].reshape(20,100000)])
        np.testing.assert_array_equal(rebuilt,v['audio'])
        np.testing.assert_array_equal(decimator.state,v['filter_final_state'])
        sr,pcm=wavfile.read(OUT/f'audio/{name}.wav')
        assert sr==50000 and pcm.dtype==np.float32
        np.testing.assert_array_equal(pcm,(v['audio']*gain).astype(np.float32))
        assert abs(pcm).max()<=.950001
        for k,value in features(v).items():np.testing.assert_array_equal(value,metrics[name]['metrics'][k])
        points=v['diagnostic_samples']
        rebuilt_raw=points[:,8]+points[:,9]+points[:,6]
        relative_error=float(np.max(abs(rebuilt_raw-points[:,-1]))/np.max(abs(points[:,-1])))
        assert relative_error<1e-12
        for j in (4,5,6,8,9):assert points[-1000:,j].std()>0,(name,j)
        cases[name]=dict(native_controls_exact=True,coefficients_and_reset_exact=True,
                         all_native_steps_finite=True,raw_to_filtered_audio_exact=True,wav_common_gain_exact=True,
                         original_proxy_definitions_exact=True,output_decomposition_relative_error=relative_error,
                         source_and_output_and_feedback_nonzero=True)
    old=load(OLD_T3)
    for k,value in features(old).items():np.testing.assert_array_equal(value,metrics['T3_existing']['metrics'][k])
    assert sha(OLD_T3)==settings['psd_reference_source_sha256']
    assert settings['actual_color_limits_db']==[-40,10]
    assert all(v['fraction_above_color_max']==0 for v in settings['saturation'].values())
    for item in settings['figures']:assert sha(OUT/'figures'/item['path'])==item['sha256']
    original=json.loads((OUT/'protected_before.json').read_text())
    allowed={'results/README.md','results/Phase1/CaseB/target_diagnostics/REPORT.md'}
    changed=[]
    for record in original:
        path=ROOT/record['path']
        assert path.is_file(),path
        assert (path.readlink().as_posix() if path.is_symlink() else None)==record['symlink'],path
        current=sha(path)
        if current==record['sha256']:continue
        assert record['path'] in allowed,path
        historical=subprocess.check_output(['git','show','HEAD:Deeplearning/'+record['path']],cwd=ROOT)
        import hashlib
        assert hashlib.sha256(historical).hexdigest()==record['sha256']
        assert path.read_bytes().startswith(historical),path
        changed.append(dict(path=record['path'],before_sha256=record['sha256'],after_sha256=current,
                            reason='Append a link to the new physical diagnostic; original content retained byte-for-byte'))
    broken=[]
    for md in (OUT/'REPORT.md',OUT/'README.md'):
        for target in re.findall(r'\]\(([^)]+)\)',md.read_text()):
            if '://' in target or target.startswith('#'):continue
            linked=(md.parent/target.split('#')[0]).resolve()
            # These two files are produced by the successful audit below.
            if linked in {OUT/'audit.json',OUT/'hashes.json'}:continue
            if not linked.exists():broken.append(dict(file=str(md),target=target))
    assert not broken,broken
    write_json(OUT/'audit.json',dict(passed=True,native_reruns=0,learning_runs=0,
               cases=cases,original_files_checked=len(original),original_files_unchanged=len(original)-len(changed),
               appended_index_documents=changed,old_T3_and_all_previous_numeric_data_preserved=True,
               figures_checked=len(settings['figures']),broken_report_links=broken,
               numerical_stability_scope='Finite and bounded statistics at dt=1e-7; no timestep-convergence or long-time stability claim.'))
    records=[dict(path=str(p.relative_to(OUT)),size_bytes=p.stat().st_size,sha256=sha(p))
             for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='hashes.json']
    write_json(OUT/'hashes.json',records)
    print(json.dumps(dict(passed=True,original_files_checked=len(original),index_appends=len(changed),
                          physics_cases=8,native_steps=16000000,learning_runs=0,figures=9)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('frequencies','audit'))
    args=parser.parse_args()
    frequency_evidence() if args.stage=='frequencies' else audit()
