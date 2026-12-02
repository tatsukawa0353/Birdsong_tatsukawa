# Birdsong 制御実験

成果物は研究目的別の[results/README.md](results/README.md)から参照する。
2026-11-26にPhase/Case/目的で再編し、再生成図・重複データを削減した。
[移行対応・削除一覧・容量比較・検証手順](results/maintenance/20261126/README.md)を保存している。
過去のmanifest/hash/PLANは計算時の原本であり、移行後は
`python -m Deeplearning.results_maintenance audit` で保持・パスを検証する。
旧report/freezeの再実行は別checkout/出力先で行い、完了成果を上書きしない。
今後の管理は[AGENTS.md](AGENTS.md)、描画設定は[plot_style.py](plot_style.py)を参照する。

現在の作業ブランチは `main_deeplearning`。研究室サーバの学習環境は
`Deeplearning/.venv-rl`（[環境手順](envs/rl/README.md)）。以下の古いPython 3.12環境の
説明は過去の再現記録で、現在の実行環境とは区別する。

Phase 0の正本は [Phase0/synthetic](results/Phase0/synthetic/REPORT.md)
に統一した。旧保存名はphase0_fixed_target_20261108であり、実行日は各manifestを参照する。
固定目標の合算報酬Aは親直下、単独報酬B/Cは `reward_ablation/`、旧ランダム目標の
全実データは `legacy_random_target/` にある。旧 `results/phase0/` は移設済み。
`main` の同じパスに残る旧4,096-step結果と取り違えない。

Issue #16の[最終学習率比較](results/Phase0/synthetic/reward_ablation/learning_rate_comparison/REPORT.md)
でPhase 0を終了した。λ=0.5のTD3/SACについてLR=0.0001を各3 seed追加し、既存LR=0.0003を読み取り専用で比較している。
Issue #17は [4手法×2λの正本索引](results/Phase1/CaseA/parameter_dimension/README.md) を最初に確認する。
0.20秒・一定1D/2D/3D・4096候補。TD3/SACを再学習せずDE λ=.5を追加し、Random λ=.5は全保存候補を再評価した。
誤差図は同一次元・同一λの4手法をまとめた24枚へ統一。旧単独手法図は削除済み。
スペクトログラムはTarget共通PSD基準でFinal/Selected Bestを分け、一定制御は集約図で確認する。
Issue #18の [3D発声領域・制限探索の診断](results/Phase1/CaseA/domain_diagnostics/README.md) は別正本。元の全域結果を保持し、範囲のみ変更した追試と比較する。
Issue #19の [制限3Dのλ比較・Actor/Critic診断](results/Phase1/CaseA/reward_weights/restricted_domain/README.md) は、
既存λ=1を保持してλ=.5を9 run追加した追試。Randomは同じ保存候補を再スコアし、
主要図は8枚に集約した。再評価・旧成果のhash照合は `python -m Deeplearning.issue19_audit`、
保存済み結果からの描画は `python -m Deeplearning.issue19_report`。
Issue #21の [Case A・一定3Dのネットワーク幅比較](results/Phase1/CaseA/network_width/README.md) は、
λ=1・同じ目標/範囲/予算を維持し、ActorとCriticの幅64/128/256を18 run比較する。
32幅はIssue #18の保存結果を参照する。検証は `python -m Deeplearning.issue21_audit`、
保存結果からの集約図・レポート更新は `python -m Deeplearning.issue21_report`。
Issue #22の [SAC128・係数和1の報酬重み比較](results/Phase1/CaseA/reward_weights/sac128/README.md) は、
`J=λ E_spec+(1−λ) E_env` のλ=.50/.75/.90を9 run比較する。旧報酬1+1とはスケールが異なる。
検証は `python -m Deeplearning.issue22_analysis audit`、保存結果からの描画は
`python -m Deeplearning.issue22_report`。Final・minJのSelected・事後min E_totalを区別する。
Issue #23の [SAC128・λ=.75の安定性診断](results/Phase1/CaseA/stability_diagnostics/README.md) は、
既存ログのStage Aを先に記録し、設定を変えず3seedを再現する。中間Critic・Actor更新と
minJ/minE_totalの別保存を診断する。検証は `python -m Deeplearning.issue23_analysis audit`、
保存結果の描画・レポート更新は `python -m Deeplearning.issue23_report`。
Issue #24の [SAC128・λ=.75のActor学習率比較](results/Phase1/CaseA/learning_rate/actor/README.md) は、
Critic/温度のLRを3e-4に固定し、Actorだけ1e-4/3e-5へ変更した6runを既存3e-4と比較する。
全更新の実効LRを監査し、Final・minJ・minE、到達と維持、行動の移動量を分けて評価する。
Issue #25の [SAC128・λ=.75のCritic学習率比較](results/Phase1/CaseA/learning_rate/critic/README.md) は、
Actor/温度LRを3e-4に固定したオンライン6runと、既存12288経験・隔離99候補での固定回帰9本を分けて評価する。
事前計画・データ分割・数値停止基準を凍結し、Final音響精度とCritic予測精度を並列に報告する。
Issue #26の [広域探索と連続局所候補の比較](results/Phase1/CaseA/exploration_strategy/README.md) は、
f0_l上限を1e7へ戻した通常SACと、局所80%・SAC20%の2半径を9runで比較する。
最初256試行を一致させ、学習候補の発見・Actorの獲得・Finalの保持を分けて記録する。
Issue #27の [Case B自己Targetの事前診断](results/Phase1/CaseB/target_diagnostics/initial_stop/README.md) は、
左右の音響結合と右f0=1e7を実libraryで確認した。指定Targetが非持続だったため、
Issueの停止条件に従ってSACは未実施。3音の物理対照・oracle一致・左右状態を保存している。
同Issueの [2026-11-26改訂：Case Bの9条件診断](results/Phase1/CaseB/target_diagnostics/high_left_force/README.md) は別成果。
指定したε_l×p_sの全9点が非持続で、SAC/TD3/PPOの学習は停止条件に従い未開始。
初回の停止記録と元の物理モデルを保持し、全候補の音・左右状態・寄与を保存した。
同Issueの [左右外力18点と3手法の再改訂結果](results/Phase1/CaseB/target_diagnostics/low_forces/REPORT.md) は、
左f0=49000、右f0=1e7/49000の18点が持続proxyを満たし、左右49000の人工Targetを選定した。
SAC/TD3/PPO×3seed×4096step（36864学習音）と297独立評価、36保存結果の独立再生を完了。
旧成果と元物理式は保持し、Final/Selected/training_best/posthoc・左右状態・共通PSD図を分けて報告した。
同Issueの [3Target×一定3D/4Dの比較](results/Phase1/CaseB/3targets_3d4d/REPORT.md) は、
指定T1/T2/T3でSAC/TD3/PPO×3seedの54run、221184学習音・1782評価・216独立再生を完了した。
中断した27本は途中成果を保持して同じseed・条件で復旧し、中断分の計算回数は別会計の範囲として記録。
物理式・過去成果を保護し、同一Target内の次元差、制御同定誤差、共通書式の集約図を報告している。

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/birdsong-audit-mpl
Deeplearning/.venv-rl/bin/python -m Deeplearning.issue17 audit
```

```bash
# 初回のB/C学習（同名成果があれば上書きしない）
PYTHONDONTWRITEBYTECODE=1 Deeplearning/.venv-rl/bin/python -m Deeplearning.issue15 --workers 6
# 保存済みデータだけから比較レポート・図を更新
PYTHONDONTWRITEBYTECODE=1 Deeplearning/.venv-rl/bin/python -m Deeplearning.issue15_report
```

既存Aだけを `issue14 --replace` で親ごと置き換える操作は、統合データを保護するため拒否する。

既存のシミュレーション・描画コードを変更せず、Issue #1–#7 の調査・数値 API・音響報酬・強化学習比較をこのフォルダに隔離した。作業結果は [REPORT.md](REPORT.md)、モデル仕様は [model_audit.md](reports/model_audit.md)、実録音の管理は [DATA_POLICY.md](reports/DATA_POLICY.md) を参照。

## 実行環境

以下はリポジトリ直下から実行する。実行済みの専用環境は `Deeplearning/.venv`。既存の `venv/` には変更を加えていない。

```bash
python3 -m venv Deeplearning/.venv
Deeplearning/.venv/bin/python -m pip install 'torch==2.14.1+cpu' --index-url https://download.pytorch.org/whl/cpu
Deeplearning/.venv/bin/python -m pip install -r Deeplearning/requirements-lock.txt
export MPLCONFIGDIR=/tmp/birdsong-mpl
Deeplearning/.venv/bin/python -m Deeplearning.model
Deeplearning/.venv/bin/python -m unittest discover -s Deeplearning/tests -v
```

Python 3.12、g++ が必要。CPU 版 PyTorch の固定版は `requirements-lock.txt` と一致させている。GPU は使っていない。PyTorch の公式 CPU インデックスにその版が必要であり、通常の PyPI だけでは `+cpu` 版を取得できない場合がある。

## 合成音実験

```bash
Deeplearning/.venv/bin/python -m Deeplearning.reproduce
Deeplearning/.venv/bin/python -m Deeplearning.run phase0
Deeplearning/.venv/bin/python -m Deeplearning.run phase1
Deeplearning/.venv/bin/python -m Deeplearning.run phase1 --config Deeplearning/configs/phase1_extended.json --output Deeplearning/results/phase1_extended
Deeplearning/.venv/bin/python -m Deeplearning.diagnostics
```

設定は `configs/`、出力は `results/`。学習曲線・最終評価・初期評価・評価に使った環境呼出回数・実行時間・seed・重み・制御値を保存する。予算は明示的に設定し、PPO のロールアウトでステップ数が丸められた場合も実際の `training_steps` を記録する。現在の Phase 0 では4096が256で割り切れるので超過しない。

SAC/TD3/PPO は32×32 MLP、CPU1スレッド、学習率0.0003。SAC/TD3 はバッチ64、学習開始256、毎ステップ更新、バッファ50000。TD3 の学習探索ノイズは標準偏差0.1。PPO はロールアウト256、バッチ64、5 epoch。残るパラメータはロックした SB3 の既定値であり、保存した `agent.zip` にも含まれる。評価は全手法とも `deterministic=True` で探索ノイズを加えない。

Phase 0 は48 kHz、周波数500–3000 Hz、振幅0–1。目標に現在の周波数・振幅を観測として与える単純な追従課題である。訓練は乱数seedによる異なるグライド、評価は固定の1000→2000 Hz。同じ波形を評価と訓練に固定して暗記させる構成ではないが、分布外の音への一般化を評価したものでもない。

Phase 1 はモデル自身の既知パラメータで作る0.35秒の目標。同じ環境でランダム行動、定数制御、既知制御、定数のランダム探索、差分進化を比較する。差分進化は CMA-ES ではなく、直接最適化の別の候補である。oracle は既知の生成パラメータを使う上限確認で、学習手法ではない。

報酬は共有スケールでの対数 PSD 誤差 + 振幅包絡誤差の負値。必要なら行動変化量の二乗平均に重みを付ける。位相合わせ、時間伸縮、各波形の独立音量正規化は行わない。即時報酬と終端全体指標は別に記録する。終了は有限時間課題の終端 `terminated=True` とし、発散も異常終端として扱う。

## 実録音（ローカル限定）

ユーザーがローカル利用許諾を確認した0.35秒版のみを使う。以下のフラグは確認済み事実を記録するもので、許諾取得を代行するものではない。

```bash
Deeplearning/.venv/bin/python -m Deeplearning.phase2 --target Deeplearning/sample_song/14412_0.35s.wav --local-permission-confirmed
Deeplearning/.venv/bin/python -m Deeplearning.private_analysis
```

結果は Git 対象外の `private_runs/phase2/`。`private_analysis` は保存した制御を再生して速度RMSを測定し、特徴量・聴取用生成音・図・ローカルレポートを作る。A は右の寄与を除外（3自由度）、B は右 `f0=1e7` 固定（4自由度）、C は左右可動（5自由度）。左/右の更新は同時に行う。全条件に同じ録音区間・SAC・seed・予算・評価関数を用いる。左右で可動自由度が異なるので、優劣を器官数だけで説明できない。

新 API や設定を変更して再実行すると既定の結果ファイルは上書きされる。比較用の実験には別の `--output` を指定する。`private_runs` の学習成果物・音声は公開コミットに加えない。

## スペクトログラムの表示設定

`plotting.py` に共通設定を集約した。以前の実録音の描画手順に合わせ、描画時に音声を `target_fs=1e7`（10 MHz）へリサンプリングしてから、`nperseg=245760`、`noverlap=184320`、`window_type='blackmanharris'` をそのまま適用する。窓は24.576 ms、ホップは6.144 ms、重複75%。10 MHzの元波形には再リサンプリングを行わない。アップサンプリングは表示条件の統一であり、元の周波数情報を増やすものではない。

表示は `cmap='gray_r'`、`vmin=-50.0`、`vmax=-20.0`。各図の最大PSDを基準とする相対dBで、周波数の表示帯域は0–10000 Hz。カラースケールと周波数帯域は別の設定である。

描画用STFTにはゼロ埋めを使わず、窓全体が音声内に収まるフレームだけを使う。横軸も最初・最後の有効なフレーム中心で切り、0秒・0.35秒の端を表示しない。0.35秒音声の表示域は0.012288–0.331776秒となる。報酬用の `acoustics.py`、学習済みモデル、保存音声、誤差の数値は変更しない。

学習し直さずに既存の図だけを更新する場合:

```bash
Deeplearning/.venv/bin/python -m Deeplearning.redraw --include-private
```

`--include-private` を省略すると合成実験の図のみ更新する。実録音由来の図は従来どおり `private_runs/` 配下にのみ保存する。

## Phase 1：基礎検証と手法比較（2026-10-31）

新しい検証結果は [Phase 1検証レポート](results/Phase1/CaseA/parameter_dimension/history/phase1_validation_20261031/REPORT.md)、結果の判断は [考察と補足計算量](results/Phase1/CaseA/parameter_dimension/history/phase1_validation_20261031/DISCUSSION.md)。実録音を使わず、Case Aの既知の一定目標について、Oracle・誤差マップを確認してから、一定1変数／10 ms時変1変数／10 ms時変2変数を順に比較する。TD3・SAC・ランダム探索・差分進化を各3 seedで実行し、各課題内の0.35秒生成本数を揃える。主評価・直接法の選択は既存の全区間音響誤差、balancedは独立した補助評価とする。RL環境のprefix差分報酬は主評価に一致し、SACにはentropy正則化もある。旧rolling報酬・balanced_alignedとは別条件である。

```bash
export MPLCONFIGDIR=/tmp/birdsong-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
Deeplearning/.venv/bin/python -m Deeplearning.phase1_validation prepare
# Oracleと誤差マップ・diagnostics_review.jsonを確認してから進める。
Deeplearning/.venv/bin/python -m Deeplearning.phase1_validation baselines
Deeplearning/.venv/bin/python -m Deeplearning.phase1_validation compare --task A
Deeplearning/.venv/bin/python -m Deeplearning.phase1_validation compare --task B
Deeplearning/.venv/bin/python -m Deeplearning.phase1_validation compare --task C
Deeplearning/.venv/bin/python -m Deeplearning.phase1_validation report
Deeplearning/.venv/bin/python -m Deeplearning.phase1_validation_audit Deeplearning/results/phase1_validation_20261031
```

`prepare` は出力先の既存ディレクトリを拒否する。再実行には各実験コマンドで同じ新しい `--output Deeplearning/results/任意の新規名` を指定し、監査CLIにはそのディレクトリを渡す。完了済みrunはコード・設定ハッシュが同じ場合のみ再利用する。旧モデル・旧実験コード・旧結果は変更しない。元振幅のfloat64 NPZとfloat32 WAV、初期・最終のスペクトログラム・包絡・制御図を保存し、SAPは未実施の独立評価として残す。最後に独立した監査CLIで音響指標を保存波形から再計算し、計算量・制御範囲・WAV振幅・全36runの存在を検査する。

## Issue #12：既存結果のオフライン診断（再学習なし）

方法は [ISSUE12_REPORT.md](reports/ISSUE12_REPORT.md)、録音由来の結果・解釈は `private_runs/issue12/REPORT.md`、ゼミ用の短縮メモは同フォルダの `SEMINAR_MEMO.md`。Issue #11の保存波形と制御を読み、活動マスク、正規化と損失成分、制御×音響応答を分ける。

```bash
Deeplearning/.venv/bin/python -m Deeplearning.issue12 ab
Deeplearning/.venv/bin/python -m Deeplearning.issue12 controls
Deeplearning/.venv/bin/python -m Deeplearning.issue12 report
```

`ab` でA/B内部メモを先に生成し、`all` で全段階を実行する。`synthetic` は数学的に作る合成音だけを公開可能な `results/reference/activity_mask/` へ保存する。入力と出力の重複を拒否し、元Issue #11の全ファイル集合とSHA256を前後照合する。報酬・物理・音声・表示を変更せず、新たな学習や報酬採用は行わない。

## Issue #11：実録音での報酬比較（ローカル限定）

方法と再現手順は [ISSUE11_REPORT.md](reports/ISSUE11_REPORT.md)、数値・図・結論は `private_runs/issue11/REPORT.md` のみ。許諾済み0.35秒を使い、TD3を先にSACも、power8・A/B/C・3 seedでbaseline対balanced_alignedを比較する。

```bash
Deeplearning/.venv/bin/python -m Deeplearning.issue11 all --local-permission-confirmed
```

`prepare`, `train`, `report` を個別指定できる。1050stepで診断し、Case内の両報酬・全seedに発散・評価失敗がなければ全6本を4200stepで新規学習する。目標・ゲイン・コードハッシュと設定を照合して再利用し、異なる条件には新しいprivate出力先を使う。録音由来の全成果物は `private_runs/` 内に保存する。

`phase2.py` 単独でも `configs/phase2_td3_baseline.json` と `configs/phase2_td3_balanced_aligned.json` で報酬を切り替えられる。従来設定の既定はbaselineのまま。SAP等の新報酬は追加していない。

## Issue #10：合成音の報酬診断とPhase 1比較

結果は [ISSUE10_REPORT.md](reports/ISSUE10_REPORT.md)。実録音を読まず、0.35秒のモデル内合成目標だけを使う。旧報酬を既定値として保持し、目標の活動マスク・帯域包絡・相対スペクトル形状・欠落ペナルティによる候補を比較する。新指標と旧誤差の改善を区別する。

```bash
Deeplearning/.venv/bin/python -m Deeplearning.issue10 all
```

段階別は `audit`（固定合成波形・感度・時間集計）、`train`（1050step×3 seed）、`baselines`（oracle/定数/ランダム/DE）、`extend`（事前条件を満たした手法を全条件4200stepで比較）、`glide`（定数目標での再現性に応じてRLまたはoracleのみ）、`report`。設定は `configs/issue10.json`、全成果物は `results/Phase1/CaseA/reward_diagnostics/`。`train`/`extend` は同設定の学習済み結果を再利用する。`report` は既存結果の整合性も再計算する。

環境の選択は `ModelConfig(loss_kind="balanced", reward_timing="context")` または `reward_timing="aligned"`。alignedは新規frame寄与を一度だけ評価し、環境の `reward_discount` を学習器のgammaと一致させる。既定は `loss_kind="baseline", reward_timing="context"`。全条件の最終 `error` は従来の `acoustics.distance`、`objective_error` は新しい全体損失、`mean_reward_cost` と `discounted_reward_cost` は実際のstep報酬の集計。表示の色範囲は報酬設定へ渡さない。

## Issue #9：発声状態と外力制御の診断

対応結果は [ISSUE9_REPORT.md](reports/ISSUE9_REPORT.md)、録音由来の比較表はローカル限定の `private_runs/issue9/REPORT.md`。合成の発声マップは `results/reference/phonation_domain/` に保存した。

```bash
Deeplearning/.venv/bin/python -m Deeplearning.issue9 all --local-permission-confirmed
```

段階別には `map`（216条件の合成状態マップ）、`neutral`（行動0の検証）、`history`（旧9実験の診断・制御メタデータ修復・既知制御の経路検証）、`train`（固定/線形/power8 × A/B/C × 3 seed）、`report` を指定できる。`history` と `train` はローカル利用許諾の確認フラグを付ける。旧Phase 2の録音区間・共通ゲイン・保存結果を用いるので、この作業環境での再実行を想定する。実験設定は `configs/issue9.json`。

`f0` は内部名を保ち、図では外力 `$f_{e,l}$`, `$f_{e,r}$` と表記する。`requested_controls` は要求値、`physical_controls` はCase Bの強制固定後の実適用値。位置の平均と運動量は `motion_mean`, `motion_std` で区別する。訓練中の数値発散数は `training_numerical_failures` に記録する。

発声側外力を固定する対照と、停止側も残す新写像をPhase 2単独で使う場合は、旧結果を上書きしない出力先を明示する。

```bash
Deeplearning/.venv/bin/python -m Deeplearning.phase2 --target Deeplearning/sample_song/14412_0.35s.wav --config Deeplearning/configs/phase2_fixed.json --output Deeplearning/private_runs/phase2_fixed --local-permission-confirmed
Deeplearning/.venv/bin/python -m Deeplearning.phase2 --target Deeplearning/sample_song/14412_0.35s.wav --config Deeplearning/configs/phase2_power8.json --output Deeplearning/private_runs/phase2_power8 --local-permission-confirmed
```

元の `configs/phase2.json` は旧線形写像の再現用として残している。固定は診断の対照であり、外力を恒久的に固定する仕様変更ではない。新写像も模倣の成功を保証しない。これらの結果には `private_analysis.py` の旧Phase 2専用レポートをそのまま適用せず、Issue #9の保存スキーマ・実験設定を用いて比較する。

API の参照: [Gymnasium Env](https://gymnasium.farama.org/api/env/)、[SB3 custom environments](https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html)、[SB3 examples](https://stable-baselines3.readthedocs.io/en/master/guide/examples.html)。

旧Phase1は正本内の [history](results/Phase1/CaseA/parameter_dimension/history/README.md) に必要な歴史情報を集約した。旧監査のprotected_beforeは当時の記録で、現行の保存検証はIssue17の新監査に切り替える。Phase0の保存済み監査ログは改変しない。

Issue #29の[Case A・3D逐次増減量制御](results/Phase1/CaseA/incremental_control/REPORT.md)は、直前値への3変数の増減量を64step適用するSAC128の12run比較。49,152学習音・768初期音、108中点評価・30補足初期値評価と独立再生を完了。Final/Selected/posthoc、学習候補/rollout途中best、初期値依存を区別し、旧絶対値制御のFinal参照平均を改善しなかった結果を保存した。
