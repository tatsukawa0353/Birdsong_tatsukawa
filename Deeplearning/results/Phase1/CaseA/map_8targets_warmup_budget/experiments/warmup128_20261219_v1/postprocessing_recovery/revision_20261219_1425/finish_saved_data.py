"""Finish the interrupted pipeline from retained results, without physical calls.

Run from the Birdsong_tatsukawa repository root with the .venv-rl interpreter.
The frozen original pipeline and training sources remain unchanged.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess

from Deeplearning.issue32_data import ROOT, OUT, read, write, sha
from Deeplearning import issue32_figures as figures
from Deeplearning.issue32_analysis import csv_read
from Deeplearning.issue32_report import report
from Deeplearning.issue32_audit import audit


def finish():
    revision = Path(__file__).resolve().parent
    pipeline_hash = sha(OUT / 'pipeline_manifest.json')
    experiment_hash = sha(OUT / 'manifest.json')
    plan_hash = sha(OUT / 'PLAN.md')
    # Compare to the version committed by the user before this repair.
    relative = (OUT / 'figures/manifest.json').relative_to(ROOT.parent)
    prior = json.loads(subprocess.check_output(
        ['git', 'show', f'HEAD:{relative.as_posix()}'], cwd=ROOT))
    expected_kinds = dict(spectrogram=48, learning=8, endpoint_errors=2,
                          controls=2, legacy_features=2, diagnostic_MAP=4,
                          diagnostic_voicing=2, f0_sensitivity=1,
                          exploration=2, policy_statistics=1)
    current = read(OUT / 'figures/manifest.json')
    if dict(Counter(r['kind'] for r in current['images'])) != expected_kinds:
        figures.maps()
        figures.exploration(True)
        figures.exploration(False)
        figures.entropy()
    figures.index_figures()
    current = read(OUT / 'figures/manifest.json')
    assert dict(Counter(r['kind'] for r in current['images'])) == expected_kinds
    for old in prior['images']:
        assert next(r for r in current['images'] if r['file'] == old['file']) == old
        assert sha(OUT / 'figures' / old['file']) == old['sha256']

    report()
    overall = read(OUT / 'overall_summary.json')
    stats = csv_read(OUT / 'target_role_summary.csv')

    def overall_row(warmup, horizon):
        return next(r for r in overall if (r['warmup'], r['horizon'], r['role'])
                    == (warmup, horizon, 'final'))

    def target_row(target, warmup, horizon, role='final'):
        return next(r for r in stats if (r['target'], r['warmup'], r['horizon'], r['role'])
                    == (target, str(warmup), str(horizon), role))

    best = min((r for r in overall if r['role'] == 'final'),
               key=lambda r: r['E_total_mean'])
    final_best = min((r for r in overall if r['role'] == 'final' and r['horizon'] == 16384),
                     key=lambda r: r['E_total_mean'])
    baseline = overall_row(16, 4096)
    def e(target, warmup, horizon):
        return float(target_row(target, warmup, horizon)['E_total_mean'])

    interpretation = [
        '## 共通条件の候補と重点Targetの解釈', '',
        f'全9共通条件（3warmup×3保存点）の最小Final平均はwarmup{best["warmup"]}・'
        f'{best["horizon"]}試行の{best["E_total_mean"]:.6f}。'
        f'基準warmup16・4096試行（{baseline["E_total_mean"]:.6f}）との差は'
        f'{best["E_total_mean"]-baseline["E_total_mean"]:+.6f}だった。'
        f'16384試行に限定するとwarmup{final_best["warmup"]}が'
        f'{final_best["E_total_mean"]:.6f}±{final_best["E_total_seedmean_sd"]:.6f}、'
        f'閾値達成{final_best["threshold_count"]}/24で最小。'
        '追加予算により全Targetが一様に改善した結果ではないため、長期化を無条件に採用しない。'
        '同じ8Target・3seed内での候補選定であり、独立な検証集合で確認した最適条件ではない。', '',
        f'- T1は全warmupで16384 Final持続発声0/3、誤差平均は約0.484。'
        'MAPには正解と下限近傍の低誤差点が存在する一方、最終Actorは獲得できていない。'
        '候補の発見とActorへの定着を区別し、物理的到達不能とはしない。',
        f'- T2は4096→16384で各warmupのFinal平均が改善し、warmup16は'
        f'{e("T2",16,4096):.6f}→{e("T2",16,16384):.6f}。'
        '16384では各条件2/3seedが閾値内で、失敗seedは残る。',
        f'- T6はwarmup16では{e("T6",16,4096):.6f}→{e("T6",16,16384):.6f}だが、'
        f'256/1024では16384で{e("T6",256,16384):.6f}/{e("T6",1024,16384):.6f}へ悪化。'
        '全条件で最終閾値達成0/3であり、初期探索の拡大だけで周波数構造の課題は解消していない。',
        f'- T5はwarmup256で{e("T5",256,4096):.6f}→{e("T5",256,16384):.6f}へ改善したが、'
        '16/1024では悪化した。T8のwarmup1024は'
        f'{e("T8",1024,4096):.6f}→{e("T8",1024,16384):.6f}、'
        '閾値内3/3→2/3へ変化した。Selectedの良さをFinalの安定した保持と解釈しない。', '',
        '音響的な周波数構造はスペクトログラムと旧定義F0/SE/HNR/SCIを併読する。'
        'NAを除外した特徴量だけから全seedの改善を主張せず、E_totalだけで制御値の一意同定も判断しない。', '',
    ]
    path = OUT / 'REPORT.md'
    text = path.read_text()
    marker = '## Target別の誤差・制御・保持'
    assert text.count(marker) == 1
    text = text.replace(marker, '\n'.join(interpretation) + '\n' + marker)
    text += ('\n## 描画停止からの復旧記録\n\n'
             '学習・診断・432モデル再生・特徴量集計の終了後、Matplotlibの'
             'Colorbar.set_ticksのlabels位置引数で図生成が停止していた。'
             '2026-12-19にkeyword指定へ修正し、保存データから不足していた7枚と索引・REPORT・最終監査を完成した。'
             '完成済み65枚の画像とmanifest行はhash・内容一致を確認し、上書きしていない。'
             '復旧による追加の学習・物理計算・音響誤差再計算は0。元の失敗記録は保持する。'
             '[変更前後hashと新コード](postprocessing_recovery/current.json)、'
             '[復旧手順](postprocessing_recovery/revision_20261219_1425/README.md)、'
             '[元の失敗記録](postprocessing_failure.json)。\n')
    path.write_text(text)
    audit()
    assert pipeline_hash == sha(OUT / 'pipeline_manifest.json')
    assert experiment_hash == sha(OUT / 'manifest.json')
    assert plan_hash == sha(OUT / 'PLAN.md')
    finished = datetime.now(timezone.utc).isoformat()
    write(OUT / 'postprocessing_progress.json', dict(stage='complete', status='complete',
          completed_utc=finished, recovery='postprocessing_recovery/current.json',
          original_failure='postprocessing_failure.json'))
    progress = read(OUT / 'job_progress.json')
    assert progress['complete_runs'] == 72 and not progress['failures']
    progress.update(status='complete', postprocessing_status='complete', completed_utc=finished,
                    recovery='postprocessing_recovery/current.json')
    write(OUT / 'job_progress.json', progress)
    write(revision / 'completion.json', dict(passed=True, completed_utc=finished,
          original_images_preserved=len(prior['images']),
          new_images=len(current['images'])-len(prior['images']),
          image_counts=expected_kinds, total_images=len(current['images']),
          training_candidates_added=0, native_sounds_added=0,
          acoustic_errors_recalculated=0, original_manifests_and_plan_unchanged=True,
          original_failure_retained=(OUT/'postprocessing_failure.json').exists(),
          final_audit_sha256=sha(OUT/'final_audit.json'),
          recovery_script_sha256=sha(Path(__file__))))
    files = [dict(path=str(p.relative_to(OUT)), bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(OUT.rglob('*'))
             if p.is_file() and p.name != 'artifact_inventory.json']
    write(OUT / 'artifact_inventory.json', dict(files=files,
          bytes=sum(r['bytes'] for r in files), excludes_self=True))
    print('Issue32 complete: 72 runs, 72 figures, 432 exact model replays, final audit passed', flush=True)


if __name__ == '__main__':
    finish()
