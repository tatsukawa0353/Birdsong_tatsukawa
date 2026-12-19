"""Read-only final checks; no retraining or extra physical calculation."""
import re
from pathlib import Path
import numpy as np
from PIL import Image
from .issue32_data import ROOT,OUT,WARMUPS,TARGETS,SEEDS,HORIZONS,BUDGET,folder,read,write,sha,ready
from .issue32_analysis import csv_read,protection


def audit():
    manifest=ready()
    for name,h in manifest['source_sha256'].items():
        assert sha(OUT/'executed_sources'/name)==h
    recovery_path=OUT/'postprocessing_recovery/current.json'
    recovery=read(recovery_path) if recovery_path.exists() else None
    for name,h in read(OUT/'pipeline_manifest.json')['source_sha256'].items():
        assert sha(OUT/'pipeline_sources'/name)==h
        actual=sha(ROOT/name)
        if actual!=h:
            assert recovery is not None,'Unrecorded postprocessing source change'
            change=recovery['source_changes'][name]
            assert change['before_sha256']==h and change['after_sha256']==actual
            assert sha(OUT/change['snapshot'])==actual
    for row in read(OUT/'pipeline_manifest.json')['external_sources']:
        assert sha(ROOT/row['source'])==sha(OUT/row['snapshot'])==row['sha256']
    study=read(OUT/'execution.json')
    assert study['complete_runs']==72 and study['training_candidates']==1179648 and study['independent_evaluations']==9288
    assert read(OUT/'training_audit.json')['passed']
    assert read(OUT/'training_audit.json')['baseline_4096_exact_runs']==24
    replay=read(OUT/'replay_audit.json')
    assert replay['passed'] and replay['sounds']==432
    assert read(OUT/'feature_audit.json')['passed'] and len(csv_read(OUT/'acoustic_features.csv'))==440
    assert read(OUT/'diagnostics/map_summary.json')['points']==read(OUT/'diagnostics/grid.json')['unique_points']
    assert sha(OUT/'diagnostics/grid.json')==manifest['grid_sha256']
    initial={}
    for w in WARMUPS:
        for t in TARGETS:
            for seed in SEEDS:
                path=folder(w,t,seed);s=read(path/'summary.json');cfg=read(path/'config.json')
                assert s['training']['episodes']==16384 and s['evaluation']['episodes']==129
                assert all(n==BUDGET-w for n in s['optimizer_steps'].values())
                for name,h in s['artifact_sha256'].items():assert sha(path/name)==h
                if seed in initial:assert initial[seed]==cfg['initial_policy_sha256']
                initial[seed]=cfg['initial_policy_sha256']
                for h in HORIZONS:
                    point=path/f'points/step_{h:05d}'
                    rows=read(point/'metrics.json')
                    for role in ('final','selected','training_best_J','training_best_E'):
                        assert rows[role]['episodes']<=h
                        with np.load(point/f'{role}.npz') as z:
                            assert z['audio'].shape==(10000,) and np.isfinite(z['audio']).all()
                    for name,digest in read(point/'hashes.json').items():assert sha(point/name)==digest
                ptr=read(path/'restart/latest.json');assert ptr['step']==16384 and sha(path/ptr['file'])==ptr['sha256']
    figures=read(OUT/'figures/manifest.json');specs=[r for r in figures['images'] if r['kind']=='spectrogram']
    assert len(specs)==48
    refs={}
    for r in figures['images']:
        p=OUT/'figures'/r['file'];assert sha(p)==r['sha256'] and not r['text_clipping']
        with Image.open(p) as im:im.verify()
        if r['kind']=='spectrogram':
            assert r['axis_label_pt']==r['tick_pt']==46 and r['all_panel_labels_ticks']
            assert r['time_limits_s']==[.012288,.18432] and r['time_shift_s']==0 and r['STFT_unchanged']
            assert r['db_limits']==[-70.,10.] and r['frequency_kHz']==[0,10]
            if r['target'] in refs:assert refs[r['target']]==r['target_reference_PSD']
            refs[r['target']]=r['target_reference_PSD']
            for e in r['seed_errors']:
                m=read(folder(r['warmup'],r['target'],e['seed'])/'points/step_16384/metrics.json')
                assert e['E_total']==m[r['role']]['acoustic_error']
            for source in r['input_files']:assert sha(ROOT/source['path'])==source['sha256']
    protection()
    missing=[]
    for doc in (OUT/'REPORT.md',OUT/'figures/README.md',OUT.parent.parent/'README.md',ROOT/'results/README.md'):
        for ref in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
            if '://' in ref or ref.startswith('#'):continue
            p=(doc.parent/ref.split('#')[0]).resolve()
            if p==(OUT/'final_audit.json').resolve():continue
            if not p.exists():missing.append(dict(document=str(doc),link=ref))
    assert not missing,missing
    write(OUT/'final_audit.json',dict(passed=True,new_runs=72,training_candidates=1179648,evaluations=9288,
        exact_baseline_prefix_runs=24,independent_model_replays_exact=432,features=440,spectrograms=48,
        all_horizon_Selected_past_only=True,all_data_models_targets_hashes_verified=True,
        all_figure_hashes_labels_ticks_time_bounds_color_scales_verified=True,
        source_snapshots_exact=True,relative_links_valid=True,physical_sounds=0))
    print('Final Issue32 audit passed',flush=True)
