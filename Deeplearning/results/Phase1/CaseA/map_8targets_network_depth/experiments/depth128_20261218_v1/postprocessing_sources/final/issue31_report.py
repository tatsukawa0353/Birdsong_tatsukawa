"""Build the reviewable report from saved summaries and independent audits."""
from .issue31_data import ROOT, OUT, BASE, DEPTHS, TARGETS, SEEDS, read, sha
from .issue31_analysis import csv_read


def fmt(value, precision=6):
    return 'NA' if value in (None, '') else f'{float(value):.{precision}f}'


def mean_sd(row, key='E_total'):
    return fmt(row[key + '_mean']) + ' ± ' + fmt(row[key + '_sample_sd'])


def report():
    execution = read(OUT / 'execution.json')
    totals = read(OUT / 'accounting.json')
    overall = read(OUT / 'overall_summary.json')
    stats = csv_read(OUT / 'target_role_summary.csv')
    endpoints = csv_read(OUT / 'endpoints.csv')
    reach = csv_read(OUT / 'first_arrival.csv')
    features = csv_read(OUT / 'acoustic_features.csv')
    baseline = read(OUT / 'preflight/baseline_audit.json')
    replay = read(OUT / 'replay_audit.json')
    protection = read(OUT / 'protection_audit.json')
    figures = read(OUT / 'figures/spectrograms_legacy_scale_20261218/render_manifest.json')
    lines = ['# Issue #31 — Case A・MAP8音のSAC隠れ層数比較', '',
        '[Issue](https://github.com/tatsukawa0353/Birdsong_tatsukawa/issues/31) / [取得本文](issue_snapshot.json) / '
        '[事前計画](PLAN.md) / [設定](config.json) / [固定manifest](manifest.json) / [表示改訂](DISPLAY_REVISION.md)。', '',
        f'新規48runは完了{execution["complete_runs"]}・失敗{execution["failed_runs"]}。'
        f'実学習{execution["training_candidates"]:,}音、独立評価{execution["independent_evaluations"]:,}音。'
        '2層の既存24runを読取専用で比較し、2層の再学習・Target再生成は0。主結果は4096試行のFinal。', '',
        '## 8音に共通する構造の比較', '',
        '| 層数 | 役割 | 8音平均 E_total ± seed平均の標本SD | 最悪Target / 平均 | 持続/24 | <=.10/24 | 全seed<=.10のTarget/8 | 一度でも<=.10/24 |',
        '|---|---|---|---|---|---|---|---|']
    for row in overall:
        lines.append(f'| {row["depth"]} | {row["role"]} | {fmt(row["E_total_mean"])} ± {fmt(row["E_total_seedmean_sample_sd"])} | '
                     f'{row["worst_target"]} / {fmt(row["worst_target_mean"])} | {row["sustained"]} | {row["threshold_count"]} | '
                     f'{row["all_seed_threshold_targets"]} | {row["ever_threshold_count"]} |')
    lines += ['', '8音平均は各seedで8Targetを等重み平均した後の3seed平均±標本SD。Target別の損失正規化の違いを含む。'
              '同じseedを対応付けた差であり、同じ初期候補列を保証しない。暫定<=.10は聴覚的同一性の保証ではない。', '']
    findings = OUT / 'FINDINGS.md'
    if findings.exists():
        lines += [findings.read_text().strip(), '']
    lines += ['## Target別のFinal', '',
              '| Target | 2層 E_total±SD | 3層 E_total±SD | 4層 E_total±SD | Δ3−2 | Δ4−2 |',
              '|---|---|---|---|---|---|']
    for t in TARGETS:
        rows = [next(r for r in stats if (r['depth'], r['target'], r['role']) == (str(d), t, 'final')) for d in DEPTHS]
        lines.append('| ' + ' | '.join([t, *(mean_sd(r) for r in rows),
            fmt(float(rows[1]['E_total_mean']) - float(rows[0]['E_total_mean'])),
            fmt(float(rows[2]['E_total_mean']) - float(rows[0]['E_total_mean']))]) + ' |')
    lines += ['', '| Target | 層数 | E_spec±SD | E_env±SD | J±SD | 持続/3 | Final<=.10/3 |',
              '|---|---|---|---|---|---|---|']
    for row in stats:
        if row['role'] == 'final':
            lines.append('| ' + ' | '.join([row['target'], row['depth'], mean_sd(row, 'E_spec'), mean_sd(row, 'E_env'),
                mean_sd(row, 'J'), row['sustained'], row['threshold_count']]) + ' |')
    lines += ['', '## 各seedとSelected→Finalの保持', '',
              '| Target | 層数 | Final seed0 / 1 / 2 | Selected seed0 / 1 / 2 | Selected平均±SD |',
              '|---|---|---|---|---|']
    for t in TARGETS:
        for d in DEPTHS:
            values = {}
            for role in ('final', 'selected'):
                values[role] = [next(r for r in endpoints if (r['target'], r['depth'], r['seed'], r['role']) == (t, str(d), str(s), role)) for s in SEEDS]
            selected = next(r for r in stats if (r['target'], r['depth'], r['role']) == (t, str(d), 'selected'))
            lines.append('| ' + ' | '.join([t, str(d), ' / '.join(fmt(r['E_total']) for r in values['final']),
                ' / '.join(fmt(r['E_total']) for r in values['selected']), mean_sd(selected)]) + ' |')
    lines += ['', 'Selectedは33独立評価の最初minJ。Finalは最終更新後Actorであり、Selectedで置換しない。'
              'posthoc=minE_totalと学習中minJも[endpoints.csv](endpoints.csv)に区別して保存した。', '',
              '| Target | 層数 | <=.10 初到達step seed0 / 1 / 2 |', '|---|---|---|']
    for t in TARGETS:
        for d in DEPTHS:
            rows = [next(r for r in reach if (r['target'], r['depth'], r['seed']) == (t, str(d), str(s))) for s in SEEDS]
            lines.append(f'| {t} | {d} | ' + ' / '.join(r['first_observed_trial'] or '未到達' for r in rows) + ' |')
    lines += ['', '初到達は0,128,...,4096の実測点だけで判定し、補間しない。'
              '[対応seed差](paired_deltas.csv)、[全独立評価](learning_curves.csv)、[全制御値と真値との差](endpoints.csv)、'
              '[Target/役割の平均±SD](target_role_summary.csv)。失敗・非持続seedの除外なし。', '',
              '## 音響指標と周波数構造', '',
              '| Target | F0推定Hz | SE | HNR dB | SCI | 旧状態 |', '|---|---|---|---|---|---|']
    for t in TARGETS:
        row = next(r for r in features if r['target'] == t and r['role'] == 'Target')
        lines.append('| ' + ' | '.join([t, fmt(row['f0_Hz'], 2), fmt(row['SE']), fmt(row['legacy_HNR_dB'], 3),
            fmt(row['SCI'], 3), row['legacy_status']]) + ' |')
    lines += ['', 'F0/SE/HNR/SCIは#30と同じ旧定義。Target/2層の保存特徴量を再利用し、新規波形にも同じ定義を適用した。'
              '判定不能はNAと理由を保存し、SE=0の旧gate戻り値にはフラグを付けた。'
              '指標は報酬に追加していない。[全152音の特徴量](acoustic_features.csv)、[NA監査](feature_audit.json)、'
              '[保存波形のPSDピーク・自己相関候補・末尾振幅](signal_diagnostics.json)。', '',
              '[Final音響指標比較](figures/final_acoustic_features.png) / [Selected音響指標比較](figures/selected_acoustic_features.png)。'
              '両者は別図とし、同じ指標列の全Target/構造で軸範囲を揃えた。NAを0にしない。', '',
              '保存された2層のT1は末尾振幅0で定常域のPSD/ACピークがなく、非持続と周波数構造不一致を区別した。'
              'T6 Targetの約779Hzに対し旧Finalは約389〜391Hzを選び、定常域PSDには約0.39kHz間隔の追加成分、'
              '自己相関には約1.28/2.56msの競合がある。周期倍化と整合的な特徴があるが、非定常/推定器の候補選択を含み、'
              'この描画だけで真の基本周期や分岐を確定しない。T2は倍音ピークのずれ、T5はseed差とSelected→Final保持も確認した。', '',
              '[2層Finalの波形/PSD/AC](figures/baseline_final_waveform_PSD_AC.png) / '
              '[2層Selectedの波形/PSD/AC](figures/baseline_selected_waveform_PSD_AC.png)。'
              '補助Welch/ACの固定ROIは.04〜.20s、波形拡大は.14〜.16s。学習損失/STFT/F0定義を変更しない。', '',
              '## Target別2×2スペクトログラム', '',
              f'ユーザー指定の改訂版は**{len(figures["images"])}枚**。'
              '[全48枚の索引](figures/spectrograms_legacy_scale_20261218/README.md)。'
              'Target・seed0・seed1・seed2の全小図で軸ラベル・数値目盛を省略しない。', '',
              '前期の12×12inch・軸46pt/目盛46ptを参照し、2×2全体は28×26inch。'
              'STFTの元時刻0.012288〜0.184320sに横軸を合わせて左右余白を除き、時刻移動や窓/STFT条件変更は0。'
              '損失を評価した音の区間は元の0〜.20sのままで、表示範囲と区別する。'
              '同Targetの全構造/seed/Final/Selectedで最大全帯域TargetPSD参照とmagma/−70〜10dBを共通化した。'
              '個別peak正規化なし、相対PSDは校正済みdB SPLではない。'
              '誤差は保存summaryから読み、再描画に伴う再学習・物理計算・音響誤差再計算は0。', '',
              '[描画設定・全入力hash・軸/目盛/切れ/重なり検査](figures/spectrograms_legacy_scale_20261218/render_manifest.json)。'
              '初回PLANの0〜.20s/目盛30ptは履歴として保持し、[表示改訂記録](DISPLAY_REVISION.md)で変更を明記した。', '',
              'この作業中に作成した改訂前の余白付き16PNGは最終保存に含めない。最終整理時点で既に不在だったため、'
              '保持データからメモリ上で元PNGを再描画し、元SHA256・容量の一致と48改訂図への対応を記録した。'
              '[旧→代替・理由・容量・SHA256](superseded_plot_cleanup.json)。元波形・数値・モデルと既存#30画像は保持し、'
              '当時の描画manifest/source snapshotは改変していない。最終保存は48スペクトログラムと16比較図。', '',
              '## 条件・パラメータ数と監査', '',
              'Case A、右α=β=0、ε_r=35M/f0_r=49000、x0=.02cm/D=.01、dt1e-7、状態/遅延/フィルタreset、.20s/50kHz。'
              '一定3D絶対値制御、ε_l25〜50M・p_s2.5〜4M・f0_l49000〜800000。'
              'f0_lは開閉外力係数で音響F0 Hzではなく、p_sもPaではない。', '',
              'SAC/MlpPolicy/ReLU、lr3e-4、batch32、gamma1、buffer50000、warmup16、train_freq1/gradient_steps1、'
              'auto_0.01、target_entropy−3、tau.005/target更新1。J=.75E_spec+.25E_env、reward=−J、E_total=E_spec+E_env。'
              '全Targetで同じ設定、独立NN/optimizer/Replay/env、転移・正解教師入力なし。', '',
              '| 隠れ層数（各幅128） | Actorの実パラメータ数 | twin Criticの実パラメータ数 |', '|---|---|---|']
    for d in DEPTHS:
        geometry = baseline['geometry'][f'depth{d}_s0']['geometry']
        lines.append(f'| {d} | {geometry["actor_parameters"]:,} | {geometry["critic_parameters"]:,} |')
    lines += ['', 'Critic数はQ1+Q2、target Criticは同数を別保持。深さと容量が同時に増えるため、深さ単独の因果効果とは結論づけない。'
              '[基準の24run/48モデル・8Target/hash・新factory監査](preflight/baseline_audit.json)、'
              '[非積分テスト](preflight/unit_tests.json)、[別保存のスモーク](preflight/smoke_execution.json)。', '',
              f'新規の{replay["sounds"]}音のモデル/制御独立再生でraw波形・action・物理制御・誤差が完全一致した。'
              '[再生監査](replay_audit.json)。[学習監査](training_audit.json)では新規196608候補の報酬/写像、'
              '各run4096 Replay検査、33独立評価前後の学習器不変、各optimizer4080更新を確認した。', '',
              f'既存{protection["files_checked"]:,}ファイル・{protection["symlinks_checked"]:,}リンクを保護し、hash/参照と元索引の接頭辞が一致。'
              '[既存成果保護](protection_audit.json)。旧Target・モデル・数値・画像は上書き/削除しない。', '',
              '## 実行会計と中断', '',
              f'正常完了した新実験の学習/評価、192再生、別スモーク140音を合計し、'
              f'**{totals["total_native_sounds"]:,}音**、native attempted={totals["native_steps_attempted"]:,}、'
              f'completed={totals["native_steps_completed"]:,} step。'
              f'48runの並列実時間は{execution["wall_s"]:.1f}s、CPU時間合計は{totals["process_cpu_s"]:.1f}s。'
              '[会計](accounting.json) / [run別実測](run_accounting.csv)。', '',
              '最初の実行セッションはSIGTERM/exit143で外部中断した。24未完了attempt、少なくとも36864学習+312評価音を別途実行したが、'
              '強制終了直前の正確な音数/native stepは不明。正式48runの完了数に混ぜず、総計を198524音だけと過小申告しない。'
              '残存計算がないことを確認後、中断ファイル96個/34,290,632bytesをSHA256付き旧→新対応で保持し、同条件を独立初期化した。'
              '完了runの重複実行は0。'
              '[中断と復旧](EXECUTION_RECOVERY.md) / [機械可読な移動・進捗記録](execution_recovery.json) / '
              '[保存検証](interruption_preservation_audit.json)。', '',
              '## 保存データからの再描画', '',
              'リポジトリ親から未使用の出力先を指定する。学習や音響誤差の再計算を伴わない。', '',
              '```bash', 'PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/birdsong-mpl \\',
              '  Deeplearning/.venv-rl/bin/python -m Deeplearning.issue31_spectrograms \\',
              '  --depths 2 3 4 --output /tmp/map8-depth-spectrograms-new', '```', '',
              '新規推論モデル・4役割raw NPZ・全4096学習履歴はruns/depth_3,depth_4、'
              'Target/2層は#30の保存先を相対参照する。推論モデルはoptimizer/Replayの再開用checkpointではない。'
              '補助図を再生成する場合もissue31_figuresの--outputで別保存先を指定する。'
              'GCRL等の追加実験・他手法・Case B・報酬/LR/探索域変更は未実施。commit/push/外部投稿なし。', '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    report()
