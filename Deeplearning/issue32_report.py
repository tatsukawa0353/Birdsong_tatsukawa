"""Automatically report the fixed study, including unsuccessful conditions."""
from datetime import datetime,timezone
import numpy as np
from .issue32_data import ROOT,OUT,PURPOSE,EXPERIMENT,WARMUPS,TARGETS,HORIZONS,BUDGET,read,write
from .issue32_analysis import csv_read


def number(x,n=6):return 'NA' if x in ('',None) else f'{float(x):.{n}f}'


def update_index(entry):
    path=ROOT/'results/README.md';text=path.read_text();begin='<!-- issue32:begin -->';end='<!-- issue32:end -->'
    block=begin+'\n'+entry+'\n'+end
    if begin in text:
        a=text.index(begin);b=text.index(end,a)+len(end);text=text[:a]+block+text[b:]
    else:text=text+('' if text.endswith('\n\n') else '\n' if text.endswith('\n') else '\n\n')+block+'\n'
    path.write_text(text)


def report():
    execution=read(OUT/'execution.json');overall=read(OUT/'overall_summary.json');stats=csv_read(OUT/'target_role_summary.csv')
    ends=csv_read(OUT/'endpoints.csv');segments=csv_read(OUT/'candidate_segments.csv');terminal=csv_read(OUT/'terminal_stability.csv')
    mapping=read(OUT/'diagnostics/map_summary.json');replay=read(OUT/'replay_audit.json');pre=read(OUT/'preflight/smoke_audit.json')
    finals=[r for r in overall if r['role']=='final'];best=min(finals,key=lambda r:r['E_total_mean'])
    achieved=[r for r in finals if r['all_24_threshold']]
    trained=[read(OUT/f'runs/warmup_{w}/{t}/seed_{s}/summary.json') for w in WARMUPS for t in TARGETS for s in (0,1,2)]
    attempted=sum(r['training']['native_steps_attempted']+r['evaluation']['native_steps_attempted'] for r in trained)
    completed=sum(r['training']['native_steps_completed']+r['evaluation']['native_steps_completed'] for r in trained)
    total=execution['training_candidates']+execution['independent_evaluations']+mapping['new_physical_sounds']+replay['sounds']+pre['total_native_sounds']
    write(OUT/'accounting.json',dict(training_sounds=execution['training_candidates'],independent_evaluation_sounds=execution['independent_evaluations'],
        map_new_sounds=mapping['new_physical_sounds'],map_reused_points=mapping['reused_points'],model_replay_sounds=replay['sounds'],
        preflight_sounds=pre['total_native_sounds'],total_native_sounds=total,
        study_native_steps_attempted=attempted,study_native_steps_completed=completed,
        diagnostic_native_steps_attempted=mapping['native_steps_attempted'],diagnostic_native_steps_completed=mapping['native_steps_completed'],
        replay_native_steps_attempted=replay['native_steps_attempted'],replay_native_steps_completed=replay['native_steps_completed'],
        preflight_nominal_native_steps=pre['total_native_sounds']*2000000,
        nominal_native_steps_if_all_complete=total*2000000,
        process_cpu_s=sum(r['process_cpu_s'] for r in trained),wall_s=execution['wall_s'],
        note='Preflight and MAP are separate from research budgets. SIGTERM preflight stopped safely at32 and resumed exactly; no lost candidates.'))
    lines=['# Issue #32 — MAP8音の長期学習・初期ランダム探索比較','',
        '[Issue](https://github.com/tatsukawa0353/Birdsong_tatsukawa/issues/32) / [本文](issue_snapshot.json) / [事前計画](PLAN.md) / '
        '[config](config.json) / [固定manifest](manifest.json) / [夜間実行方式](EXECUTION_METHOD.md)。','',
        f'新規72runは完了{execution["complete_runs"]}・失敗{execution["failed_runs"]}。各16384候補（warmupを含む）で、'
        f'**{execution["training_candidates"]:,}学習音・{execution["independent_evaluations"]:,}独立評価音**を実施した。'
        '4096/8192/16384は同じrunの保存点であり、各時点のために再学習していない。','',
        '**最終16384試行の全24runでE_total<=.10を達成した条件：** '+
        (', '.join(f'warmup{r["warmup"]}' for r in achieved if r['horizon']==16384) or 'なし（未達）')+'。'
        'この閾値は暫定的な研究目標で、聴覚的90%一致を意味しない。','',
        f'比較した共通条件のうちFinalの8音平均が最も小さかったのはwarmup{best["warmup"]}・{best["horizon"]}試行、'
        f'E_total={best["E_total_mean"]:.6f}±{best["E_total_seedmean_sd"]:.6f}。'
        'これは3seed・既知8Targetでの探索的候補であり、唯一の最適条件や統計的優劣の確定ではない。Targetごとの条件の事後選択は行わない。','',
        '## 共通条件と予算の比較','',
        '| warmup | 試行 | 役割 | 8音平均E_total±seed平均SD | 最悪Target / 平均 | 持続/24 | <=.10/24 | 全seed達成Target/8 | 全24達成 |',
        '|---|---|---|---|---|---|---|---|---|']
    for r in overall:
        lines.append(f'| {r["warmup"]} | {r["horizon"]} | {r["role"]} | {r["E_total_mean"]:.6f} ± {r["E_total_seedmean_sd"]:.6f} | '
            f'{r["worst_target"]} / {r["worst_target_mean"]:.6f} | {r["sustained"]} | {r["threshold_count"]} | {r["all_seed_threshold_targets"]} | {r["all_24_threshold"]} |')
    lines+=['','8音平均は各seedで8Targetを等重み平均した後の3seed平均±標本SD(ddof1)。各Targetの誤差正規化の違いを含む。'
        'Finalは各時点の更新後Actor、Selectedはその時点以前の独立評価で最初のminJ。SelectedでFinalを置換していない。','',
        '| warmup | 16384時のActor/Critic/entropy更新回数（各々） | 4096→16384でFinal平均が改善したTarget/8 |',
        '|---|---|---|']
    for w in WARMUPS:
        improved=sum(float(next(r['E_total_mean'] for r in stats if (r['warmup'],r['horizon'],r['target'],r['role'])==(str(w),'16384',t,'final')))<
                     float(next(r['E_total_mean'] for r in stats if (r['warmup'],r['horizon'],r['target'],r['role'])==(str(w),'4096',t,'final'))) for t in TARGETS)
        lines.append(f'| {w} | {BUDGET-w} | {improved} |')
    lines+=['','同じ試行予算の比較であり、warmup拡大により更新回数が減る。総stepとwarmup以外の学習条件は固定。'
        '[同seed差と同run4096との差](paired_deltas.csv)。','',
        '## Target別の誤差・制御・保持','',
        '| Target | warmup | 試行 | Final E_total±SD | E_spec±SD | E_env±SD | J±SD | Selected E_total±SD | 持続/3 | <=.10/3 |',
        '|---|---|---|---|---|---|---|---|---|---|']
    for t in TARGETS:
        for w in WARMUPS:
            for h in HORIZONS:
                r=next(r for r in stats if (r['warmup'],r['horizon'],r['target'],r['role'])==(str(w),str(h),t,'final'))
                sel=next(r for r in stats if (r['warmup'],r['horizon'],r['target'],r['role'])==(str(w),str(h),t,'selected'))
                def ms(row,k):return number(row[k+'_mean'])+' ± '+number(row[k+'_sample_sd'])
                lines.append('| '+' | '.join([t,str(w),str(h),*(ms(r,k) for k in ('E_total','E_spec','E_env','J')),ms(sel,'E_total'),r['sustained'],r['threshold_count']])+' |')
    lines+=['','[全seedのFinal/Selected/学習候補minJ・minEと物理制御](endpoints.csv)、'
        '[全129評価点・entropy/行動分散](learning_curves.csv)、[初到達](first_arrival.csv)、[終盤1024試行の9評価点と保持](terminal_stability.csv)。'
        '初到達は実測128試行刻みで、補間しない。Finalが閾値内でも終盤の全点が閾値内とは限らない。','',
        '| warmup | Final<=.10なのに終盤9点すべて<=.10ではないrun数（16384） |', '|---|---|']
    for w in WARMUPS:
        n=sum(r['final_threshold']=='True' and r['all_late_evaluations_threshold']!='True' for r in terminal if r['warmup']==str(w) and r['horizon']=='16384')
        lines.append(f'| {w} | {n} |')
    lines+=['','## T1の発見・定着と独立誤差MAP','',
        '過去データは#30の2層3runと#31の3/4層6runを使い、2層を二重計上していない。'
        '[過去T1の区間集計](historical_T1_segments.csv)、[新規全Targetの候補分布・区間集計](candidate_segments.csv)。'
        '持続発声率は方策依存の実測で、探索空間の発声体積ではない。','',
        '| warmup | 初期ランダム持続/候補 | 学習後持続/候補 | 候補で<=.10発見run/3 | 16384 Final持続/3 | Final<=.10/3 |',
        '|---|---|---|---|---|---|']
    for w in WARMUPS:
        rand=[r for r in segments if (r['warmup'],r['target'],r['group'])==(str(w),'T1','initial_random')]
        learned=[r for r in segments if (r['warmup'],r['target'],r['group'])==(str(w),'T1','learned_all')]
        r=next(r for r in stats if (r['warmup'],r['horizon'],r['target'],r['role'])==(str(w),'16384','T1','final'))
        discovered=sum(int(r['E_le_0p10'])>0 for r in rand+learned)
        discovery_seeds={r['seed'] for r in rand+learned if int(r['E_le_0p10'])>0}
        lines.append(f'| {w} | {sum(int(r["sustained"]) for r in rand)}/{sum(int(r["count"]) for r in rand)} | '
            f'{sum(int(r["sustained"]) for r in learned)}/{sum(int(r["count"]) for r in learned)} | {len(discovery_seeds)} | {r["sustained"]} | {r["threshold_count"]} |')
    lines+=['','正解(26M,2.6M,49000)は既存Targetと別環境oracleでbit一致・E_total=J=0を再確認した。'
        '真値は診断だけに使用し、学習の観測・初期探索・Replayへ投入していない。','',
        f'事前union格子は{mapping["points"]}点、保存波形の完全一致制御{mapping["reused_points"]}点を再利用し、'
        f'新規物理計算は{mapping["new_physical_sounds"]}音。'
        '[固定格子](diagnostics/grid.json)、[全測定値と波形hash](diagnostics/map.csv)、[既存波形の照合](diagnostics/existing_wave_catalogue.json)。','',
        '| f0_l断面 | 格子 | 測定点 | 持続 | E_total<=.10点 | 最小E_total |', '|---|---|---|---|---|---|']
    for r in mapping['slices']:
        lines.append(f'| {r["f0_l"]:g} | {r["group"]} | {r["points"]} | {r["sustained"]} | {r["low_error"]} | {r["minimum_E"]:.6f} |')
    near=[r for r in mapping['truth_coordinate_f0_sensitivity'] if r['f0_l']>49000 and not r['failed'] and r['E_total']<=.1]
    lines+=['','正解と同じε_l/p_sで、f0_lを下限より大きくした測定点のうちE_total<=.10だった値：'+
        (', '.join(f'{r["f0_l"]:g}' for r in near) or 'この格子では観測なし')+'。'
        '有限格子の観測であり、点の間や未測点の発声・低誤差を補間で断定しない。'
        'tanh境界近傍の感度、探索不足、報酬地形、Critic/Actorの定着の問題を分け、唯一の原因を確定しない。'
        '探索図は全f0_lの3D点をε_l–p_sへ投影しており、固定f0_lのMAP断面とは区別する。'
        '追加のCritic予測Q対実測Jの分析は未実施。','',
        '## 音響特徴量と図','',
        'F0/SE/HNR/SCIは#30と同じ旧定義で評価し、TargetとA4096の既存保存値を再利用した。'
        '不明F0/SCIはNAと理由を保持し、旧SE0のgate戻り値を測定されたentropy0と同一視しない。'
        '[全440音の特徴量](acoustic_features.csv)、[特徴量監査](feature_audit.json)。'
        '音響F0 Hzと外力係数f0_lを区別する。低音響誤差から制御の一意同定を主張しない。','',
        '[全図の索引](figures/README.md)。最終16384の48スペクトログラムは各2×2、全小図に両軸ラベルと数値目盛、'
        '軸/目盛46pt・28×26inch・STFT実時刻0.012288〜0.184320s。'
        '同Targetの全条件/seed/Final/Selectedで最大全帯域TargetPSD参照、magma/−70〜10dBを共用。'
        '相対PSDでdB SPLではなく、個別peak正規化なし。STFT/時刻/損失区間0〜.20sは変更していない。'
        '図は保存波形/保存誤差だけから作成し、図のための再学習や物理計算は0。'
        '学習曲線は全129点・個別seedと平均±標本SDを表示し、平滑化・間引きなし。','',
        '## 再現性・夜間実行・会計','',
        '実効設定は2層128×128 SAC/ReLU、LR3e-4、batch32、gamma1、buffer50000、auto_0.01、'
        'target_entropy−3、tau.005/更新1、1episode=1action。物理・報酬・範囲は既存のまま。'
        'J=.75E_spec+.25E_env、reward=−J、共通E_total=E_spec+E_env。'
        '更新回数・初期探索を監査し、診断データをReplayへ混ぜていない。','',
        'Aの24runの4096prefixは#30の行動・報酬・Actor・optimizer・Replay・RNGに完全一致した。'
        '総16384に由来するprogress値の違いは定数LRで学習結果に影響しなかった。'
        '短いSIGTERM試験で32候補後に安全保存・新しい学習器へ復元し、連続実行の128候補と全履歴/学習器が一致。'
        '[事前監査](preflight/baseline_audit.json)、[warmup検査](preflight/unit_tests.json)、[物理スモークと復旧](preflight/smoke_audit.json)、'
        '[全学習監査](training_audit.json)。','',
        f'各horizonのFinal/Selectedモデルを独立環境で計{replay["sounds"]}音再生し、raw波形・action・物理制御・誤差が完全一致した。'
        '[再生監査](replay_audit.json)。推論モデルとは別にoptimizer/Replay/RNGを含む再開状態を保持した。'
        '不要になった一時再開世代だけを新しい状態の照合後に整理し、各runのrestart/retired.jsonへ旧→新・理由・容量・SHA256を残した。','',
        '実行はサーバのnohup+setsidで端末から分離し、親起動コマンド終了後の継続をprobeで確認した。'
        '最大30 worker・各1thread、診断は最大2枠を同じpool内で使用。サーバ設定変更なし。'
        '[起動PID/状態確認コマンド](launcher.json)、[ジョブ進捗](job_progress.json)、[ログ](run.log)、'
        '[永続実行の検証](preflight/persistence_audit.json)。','',
        f'正式学習/独立評価・診断・モデル再生・事前検査を含む追加native音は{total:,}。'
        f'正式研究の並列実時間{execution["wall_s"]:.1f}s、CPU時間合計{sum(r["process_cpu_s"] for r in trained):.1f}s。'
        '[分離会計](accounting.json)、[run別実測](run_accounting.csv)。'
        '既存Target/学習/モデル/図を保護し、原本PLAN/manifest/source snapshotは変更しない。'
        '[既存成果保護監査](protection_audit.json)、[最終整合監査](final_audit.json)。','',
        'GCRL・転移・別手法・Case B・報酬/LR/entropy/範囲変更・追加深さ比較は未実施。'
        '未達でも後から条件を追加しない。今後の候補は探索/entropy、報酬成分・持続性、Critic診断、深さで、'
        '今回だけで唯一の原因や変更不要性を断定しない。commit/push/外部投稿なし。','']
    (OUT/'REPORT.md').write_text('\n'.join(lines))
    (PURPOSE/'README.md').write_text('# Case A・MAP8音のwarmupと学習予算\n\n'
        f'[実験 {EXPERIMENT}](experiments/{EXPERIMENT}/REPORT.md) — 72run完了。'
        f'Final8音平均の最小はwarmup{best["warmup"]}・{best["horizon"]}試行で{best["E_total_mean"]:.6f}。\n\n'
        f'[48枚のTarget別スペクトログラムと比較図](experiments/{EXPERIMENT}/figures/README.md)。\n')
    entry=f'2026-12-19 Issue #32：[Case A・MAP8音の長期学習/warmup比較](Phase1/CaseA/map_8targets_warmup_budget/README.md)。'
    entry+=f'72run・1,179,648学習音・9,288独立評価を完了。同run4096/8192/16384を比較し、A4096の24runは#30と完全一致。'
    entry+=f'最小のFinal8音平均はwarmup{best["warmup"]}・{best["horizon"]}の{best["E_total_mean"]:.6f}。'
    entry+='T1の固定誤差MAP・候補分布、全条件の保持/音響特徴量、48スペクトログラムとモデル再生監査を保存。'
    update_index(entry)
