"""Retain provenance and remove superseded, regenerable trial plots only."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import shutil
from .issue31_data import ROOT, OUT, read, write, sha


def cleanup_plots():
    revised = OUT / 'figures/spectrograms_legacy_scale_20261218'
    current = read(revised / 'render_manifest.json')
    assert len(current['images']) == 48 and current['complete_depths'] == [2, 3, 4]
    assert current['all_inputs_hash_unchanged']
    destination = {(r['depth'], r['target'], r['role']): r for r in current['images']}
    log = OUT / 'superseded_plot_cleanup.json'
    if log.exists():
        assert read(log)['completed']
        return
    rows = []
    for row in read(OUT / 'figures/figures_baseline.json'):
        if row['kind'] != 'spectrogram_2x2':
            continue
        old = OUT / 'figures' / row['file']
        new = destination[row['depth'], row['target'], row['role']]
        replacement = revised / new['file']
        assert sha(old) == row['image_sha256'] and sha(replacement) == new['sha256']
        assert [r['E_total'] for r in row['seed_errors']] == [r['E_total'] for r in new['seed_errors']]
        rows.append(dict(old=str(old.relative_to(ROOT)), new=str(replacement.relative_to(ROOT)),
            bytes=old.stat().st_size, SHA256=sha(old), replacement_SHA256=sha(replacement),
            reason='Superseded trial display from this session; user-requested46pt ticks and actual STFT time bounds replace it. Raw data/models and pre-existing Issue30 plots retained.',
            reproduction='Display-only from retained NPZ+saved error; no physical integration or learning'))
    assert len(rows) == 16
    write(log, dict(completed=False, created_utc=datetime.now(timezone.utc).isoformat(), files=rows))
    for row in rows:
        (ROOT / row['old']).unlink()
    for row in rows:
        assert not (ROOT / row['old']).exists() and sha(ROOT / row['new']) == row['replacement_SHA256']
    write(log, dict(completed=True, created_utc=datetime.now(timezone.utc).isoformat(), files=rows,
        removed_files=len(rows), removed_bytes=sum(r['bytes'] for r in rows),
        original_numerical_or_model_files_deleted=0, historical_manifests_changed=False))


def figure_index():
    items = []
    for stage in ('baseline', 'summary'):
        items.extend(r for r in read(OUT / f'figures/figures_{stage}.json') if r['kind'] != 'spectrogram_2x2')
    lines = ['# MAP8音・深さ比較の図索引', '',
        '[全48枚のTarget別2×2スペクトログラム（改訂版）](spectrograms_legacy_scale_20261218/README.md)。', '',
        '軸・目盛46pt、全小図に両軸と数値目盛、元STFT実時刻0.012288〜0.184320s。'
        '同Targetの全構造/seed/Final/SelectedでTarget最大PSD基準とmagma/−70〜10dBを共用する。', '',
        '誤差・制御の点はseed0=丸、seed1=四角、seed2=三角。線は3seed平均、薄い帯は標本SD(ddof1)。',
        '特徴量図のNAは未評価、SEの0*は旧gate戻り値で測定されたゼロentropyとは解釈しない。', '']
    for item in items:
        lines.append(f'- [{item["file"]}]({item["file"]})')
    lines += ['', '初回の余白付き16枚は最終保存に含めない。最終整理時に既に不在だった元PNGは、メモリ上の再描画で元SHA256・容量を照合した。'
              '元データ/モデルと既存#30画像は保持。[旧→代替・容量・SHA256](../superseded_plot_cleanup.json)。'
              '歴史的figures_baseline.json/figure_audit.jsonの初回画像記録は当時の記録として改変していない。'
              '現在の図・データの整合性は[最終監査](../final_audit.json)。']
    (OUT / 'figures/README.md').write_text('\n'.join(lines) + '\n')


def provenance():
    names = ['issue31_analysis.py', 'issue31_figures.py', 'issue31_spectrograms.py',
             'issue31_report.py', 'issue31_audit.py', 'issue31_finalize.py', 'tests/test_issue31_figures.py',
             'plot_style.py', 'acoustic_views.py', 'plotting.py', 'issue30_features.py', 'evaluation.py',
             '../legacy/analysis/Birdsong_HNR_index.py', '../legacy/analysis/Birdsong_complex_ver2.0.py',
             '../legacy/analysis/kashika_10*10_2.py']
    records = []
    for name in names:
        src = ROOT / name
        local = name if not name.startswith('../') else 'legacy/' + Path(name).name
        dest = OUT / 'postprocessing_sources/final' / local
        if dest.exists():
            assert sha(dest) == sha(src)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        records.append(dict(source=name, snapshot=str(dest.relative_to(OUT)), sha256=sha(src)))
    write(OUT / 'postprocessing_manifest.json', dict(sources=records,
        versions={name: importlib.metadata.version(name) for name in ('matplotlib', 'SciencePlots', 'Pillow', 'pandas', 'numpy', 'scipy')},
        updated_spectrogram_display='Explicit user instruction recorded in DISPLAY_REVISION.md',
        learning_source_manifest_unchanged=True))


def inventory():
    path = OUT / 'artifact_inventory.json'
    records = [dict(path=str(p.relative_to(OUT)), bytes=p.stat().st_size, sha256=sha(p))
               for p in sorted(OUT.rglob('*')) if p.is_file() and p != path]
    write(path, dict(files=records, bytes=sum(r['bytes'] for r in records),
                    excludes_self=True, external_baseline='Read-only references to map_8targets; not copied'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('cleanup_plots', 'figure_index', 'provenance', 'inventory'))
    globals()[parser.parse_args().stage]()
