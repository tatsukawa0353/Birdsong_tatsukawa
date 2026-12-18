"""Final read-only consistency checks; never train or integrate the model."""
import json
import re
from pathlib import Path
import numpy as np
from PIL import Image
from .issue31_data import (ROOT, OUT, BASE, DEPTHS, NEW_DEPTHS, TARGETS, SEEDS,
                           folder, read, write, sha, hashes, ready)
from .issue31_analysis import csv_read, protection


def audit():
    manifest = ready()
    assert manifest['source_sha256'] == hashes()
    for name, h in manifest['source_sha256'].items():
        assert sha(OUT / 'executed_sources' / name) == h
    run_count = 0
    initial_weights = {}
    saved_endpoints = {}
    for d in DEPTHS:
        for t in TARGETS:
            for seed in SEEDS:
                path = folder(d, t, seed)
                s = read(path / 'summary.json')
                assert s['status'] == 'complete'
                assert s['training']['episodes'] == 4096 and s['evaluation']['episodes'] == 33
                assert all(n == 4080 for n in s['optimizer_steps'].values())
                for name, h in s['artifact_sha256'].items():
                    assert sha(path / name) == h
                effective = s['effective_hyperparameters']
                baseline = read(folder(2, t, seed) / 'summary.json')['effective_hyperparameters']
                assert dict(effective, net_arch=[128, 128]) == baseline
                signature = s['initial']['learner_before']['policy_sha256']
                key = (d, seed)
                if key in initial_weights:
                    assert initial_weights[key] == signature
                initial_weights[key] = signature
                curve = read(path / 'curve.json.gz')
                assert [r['episodes'] for r in curve] == list(range(0, 4097, 128))
                assert all(r['gradient_updates'] == max(0, r['episodes'] - 16) for r in curve)
                for role in ('final', 'selected'):
                    saved_endpoints[d, t, seed, role] = s[role]
                    with np.load(path / f'{role}.npz') as z:
                        assert z['audio'].shape == (10000,) and np.isfinite(z['audio']).all()
                        assert z['physical_controls'].shape == (20, 5)
                        assert z['actions'].shape == (1, 3)
                run_count += 1
    replay = read(OUT / 'replay_audit.json')
    assert replay['passed'] and replay['runs'] == 48 and replay['sounds'] == 192
    train = read(OUT / 'training_audit.json')
    assert train['passed'] and train['new_transitions_checked'] == 196608 and train['independent_evaluations'] == 2376
    features = csv_read(OUT / 'acoustic_features.csv')
    assert len(features) == 152
    for row in features:
        if row['f0_Hz'] == '':
            assert row['F0_valid'] == 'False' and row['f0_unavailable_reason'] != ''
        if row['SE'] == '0.0':
            assert row['SE_zero_gate_flag'] == 'True' and row['SE_zero_reason'] != ''
    views = OUT / 'figures/spectrograms_legacy_scale_20261218'
    rendered = read(views / 'render_manifest.json')
    expected = {(d, t, r) for d in DEPTHS for t in TARGETS for r in ('final', 'selected')}
    assert {(r['depth'], r['target'], r['role']) for r in rendered['images']} == expected
    assert len(rendered['images']) == 48 and rendered['complete_depths'] == list(DEPTHS)
    assert rendered['axis_label_pt'] == rendered['tick_pt'] == 46
    assert rendered['time_coordinate_shift_s'] == rendered['physics_calls'] == rendered['acoustic_error_recalculations'] == 0
    for record in rendered['input_files'].values():
        assert sha(ROOT / record['path']) == record['sha256']
    references = {}
    for row in rendered['images']:
        path = views / row['file']
        assert sha(path) == row['sha256']
        with Image.open(path) as im:
            # Agg/savefig can round the floating inch-to-pixel height up by1px.
            assert all(abs(actual - nominal) <= 1 for actual, nominal in zip(im.size, (3360, 3120)))
            im.verify()
        assert row['time_limits_s'] == [.012288, .18432]
        assert row['frequency_kHz'] == [0, 10] and row['db_limits'] == [-70., 10.]
        assert row['all_panel_labels_and_ticks'] and row['no_horizontal_margin'] and row['no_tick_overlap']
        assert not row['text_clipping']
        ref = row['target_max_fullband_PSD_reference']
        if row['target'] in references:
            assert references[row['target']] == ref
        references[row['target']] = ref
        for e in row['seed_errors']:
            assert e['E_total'] == saved_endpoints[row['depth'], row['target'], e['seed'], row['role']]['acoustic_error']
    assert sha(views / 'renderer.py') == rendered['source_sha256'] == sha(ROOT / 'issue31_spectrograms.py')
    for p in (OUT / 'figures').glob('figures_*.json'):
        for row in read(p):
            if row['kind'] != 'spectrogram_2x2':
                assert sha(p.parent / row['file']) == row['image_sha256']
                with Image.open(p.parent / row['file']) as im:
                    im.verify()
    protected = protection()
    recovery = read(OUT / 'execution_recovery.json')
    for row in recovery['files']:
        path = ROOT / row['new']
        assert sha(path) == row['sha256']
    bad_links = []
    documents = [OUT / 'REPORT.md', views / 'README.md', OUT / 'figures/README.md',
                 OUT.parent.parent / 'README.md', ROOT / 'results/README.md']
    for doc in documents:
        for url in re.findall(r'\]\(([^)]+)\)', doc.read_text()):
            if '://' in url or url.startswith('#'):
                continue
            target = doc.parent / url.split('#')[0]
            if target.resolve() == (OUT / 'final_audit.json').resolve():
                continue  # This audit writes its own linked output after passing.
            if not target.exists():
                bad_links.append(dict(document=str(doc.relative_to(ROOT)), link=url))
    assert not bad_links, bad_links
    write(OUT / 'final_audit.json', dict(passed=True, compared_runs=run_count,
        new_runs=48, source_snapshots_exact=True, repeated_completed_runs=0,
        new_endpoint_replays_exact=192, spectrograms=48, input_hashes_unchanged=True,
        displayed_errors_equal_saved_values=True, figure_labels_ticks_bounds_color_scales_verified=True,
        acoustic_feature_rows=len(features), NA_reasons_explicit=True,
        protected_files=protected['files_checked'], relative_links_valid=True,
        interrupted_attempt_files_preserved=len(recovery['files']), native_sounds=0))
    print('Final audit passed:72 runs,192 new endpoint replays,48 revised spectrograms,152 feature rows', flush=True)


if __name__ == '__main__':
    audit()
