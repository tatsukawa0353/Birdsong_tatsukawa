# 研究成果の索引

成果物は研究段階・Case・目的で管理する。Issueは経緯を追う識別子とし、改訂ごとに成果フォルダを無制限に増やさない。2026-11-26に整理した。[整理結果・削除/移動/検証記録](maintenance/20261126/REPORT.md)と[旧→新対応表](maintenance/20261126/folder_mapping.csv)を参照。

| 段階・目的 | 保存先 | 内容 |
|---|---|---|
| Phase 0 | [synthetic](Phase0/synthetic/REPORT.md) | 固定合成Target、手法・報酬・学習率比較。旧ランダム目標も識別して保持 |
| Case A・探索次元 | [parameter_dimension](Phase1/CaseA/parameter_dimension/README.md) | 一定1D/2D/3D、直接探索とRL、Issue 13/17等の履歴 |
| Case A・発声領域 | [domain_diagnostics](Phase1/CaseA/domain_diagnostics/README.md) | 全域/制限3D、発声と模倣精度の診断 |
| Case A・報酬診断 | [reward_diagnostics](Phase1/CaseA/reward_diagnostics/) | Issue10の合成0.35秒。結果本文は[旧報告](../reports/ISSUE10_REPORT.md) |
| Case A・ネット幅 | [network_width](Phase1/CaseA/network_width/REPORT.md) | 32/64/128/256、今後の幅選択の根拠 |
| Case A・報酬重み | [reward_weights](Phase1/CaseA/reward_weights/) | restricted_domain: Issue19、sac128: Issue22。報酬のスケールを区別 |
| Case A・学習率 | [learning_rate](Phase1/CaseA/learning_rate/) | actor/criticを分離、固定回帰データも保持 |
| Case A・安定性 | [stability_diagnostics](Phase1/CaseA/stability_diagnostics/REPORT.md) | Selected/Final乖離、Actor/Critic診断 |
| Case A・探索戦略 | [exploration_strategy](Phase1/CaseA/exploration_strategy/REPORT.md) | 広域探索と局所候補生成 |
| Case B・物理診断 | [target_diagnostics](Phase1/CaseB/target_diagnostics/REPORT.md) | 27条件の発声、初回/改訂の停止理由、b3_c00の予備9run |
| Case B・主要学習 | [3targets_3d4d](Phase1/CaseB/3targets_3d4d/REPORT.md) | T1/T2/T3 ×3D/4D ×SAC/TD3/PPO ×3seed、54run |
| 基準・検証 | [reference](reference/) | 基準音、実装診断、発声マップ、活動マスク、環境検証記録 |

新条件は同じ研究目的の下で実験IDと設定ファイルを付ける。学習値・履歴・Target・固有の必要モデル/生データを維持する一方、図は集約比較を中心とし、実験終了時に不要画像・中間/一時生成物を整理する。条件変更と未実施の計算を記録する。新実験前に重複を調べる。実行中の計算に影響する整理は行わない。

描画設定の正本は [plot_style.py](../plot_style.py)。新規図/再描画ではそのcontextを使い、SciencePlots・従来のフォント・46/30/29pt・4pt実線・薄い標本SD帯を共通化する。グリッド、不要タイトル、平滑化、間引きは使用しない。全画像の再描画は今回行っていない。

完了済み実験のmanifest・hash・実行コードsnapshot・計算時PLANは当時の原本である。旧パスを直接開く代わりに [result_paths.resolve](../result_paths.py) を使う。重複ファイルは相対symlinkで正本に集約しており、移行監査で全バイト一致を確認する。リンクを含めて保存/移送する。再描画・追加実験は別の出力先へ書き、正本を上書きしない。削除が不確かなモデルは[保留一覧](maintenance/20261126/deferred_deletions.csv)にある。

現在の保持・パス検証と、物理計算を行わない再描画は[移行後の利用手順](maintenance/20261126/README.md)。旧監査の当時の「削除0」等の主張はその時点の記録であり、今回の削除方針に合わせて書き換えていない。

2026-11-30追加：[Case B・右ε拡張とT3候補8条件の物理診断](Phase1/CaseB/target_diagnostics/epsilon_right_20261130/REPORT.md)。指定8音のみを計算し、C3/C7を視覚評価用候補として提示。左右の主要ピークと共通基本周期を区別した。正式T3・学習探索域は未変更、追加学習0。

2026-11-30 Issue #28：[正式新T3 C3・3D/4D比較](Phase1/CaseB/new_T3_C3_3d4d/REPORT.md)。Issue #28でC3を正式採用し、SAC/TD3/PPO×3seed×3D/4Dの18run・73,728学習音を完了。594独立評価・72詳細再生を監査し、SACの4Dで音響誤差が低下した一方、左右振動状態・制御同定との違いを確認した。旧Target・学習成果・探索域は保持した。

2026-12-01 Issue #29：[Case A・逐次増減量制御](Phase1/CaseA/incremental_control/REPORT.md)。制限/広域×絶対誤差/改善量報酬の12run・49,152学習音を完了。108中点評価と30補足初期値rolloutの独立再生を確認。全条件で旧絶対値SACの対応するFinal参照平均を改善せず、発見とActor終端保持の差を記録した。

2026-12-04：[Case A・SAC128×128・λ=0.75のFinal全seed比較](Phase1/CaseA/reward_weights/sac128/figures/lambda_0p75_final_4096_20261204/comparison_target_seed0_seed1_seed2.png)。保存済み4096stepの`final.npz`からTarget・Seed 0・1・2を横並び表示し、[同じ保存先](Phase1/CaseA/reward_weights/sac128/figures/lambda_0p75_final_4096_20261204/)に個別PNG4枚も保存。既存`audio_final.png`と同じ表示STFT・Target全帯域最大PSD基準・magma/−70～10dB・0～10kHz・0.012288～0.184320秒を維持し、共通研究書式を使用した。[入力hash・描画条件](Phase1/CaseA/reward_weights/sac128/figures/lambda_0p75_final_4096_20261204/render_metadata.json)、[描画コード](../casea_sac128_final_spectrograms.py)を保持。再描画はリポジトリ親から`Deeplearning/.venv-rl/bin/python -m Deeplearning.casea_sac128_final_spectrograms --output /tmp/casea-sac128-final-new`（未使用の出力先を指定）。追加学習・物理計算0、既存成果物のhash・リンク先を照合した。

2026-12-16 Issue #30：[Case A・前期SE MAP指定8音の単一音学習](Phase1/CaseA/map_8targets/REPORT.md)。SAC128×128・λ=.75を固定し、8Target×3seedの24run・98,304学習音・792独立評価を完了。96音の保存モデル/制御再生が完全一致。Final平均E_totalはT7が0.06046±0.00242、T1が0.49812±0.00047（T1は持続0/3）で、FinalとSelected/学習bestの差を記録。旧f0=49000の元MAP・音声は未取得のため8点散布図で評価し、GCRL等の追加学習は未実施。モデル・Target/WAV・履歴・比較図・再現監査を同保存先に保持した。

2026-12-18 Issue #31：[Case A・MAP8音のSAC隠れ層数比較](Phase1/CaseA/map_8targets_network_depth/README.md)。幅128固定、3/4層の48run・196,608学習音・1,584独立評価を完了し、既存2層24runを読取専用で比較した。192音の新規モデル/制御再生が完全一致。Finalの8音平均E_totalは2/3/4層で0.16430/0.18114/0.18382で、2層を共通基準として維持する。T2は深さ追加で改善した一方、T1の非持続とSelected→Finalの劣化が残った。[Target別2×2スペクトログラム48枚の表示改訂版](Phase1/CaseA/map_8targets_network_depth/experiments/depth128_20261218_v1/figures/spectrograms_legacy_scale_20261218/README.md)は前期の軸/目盛46pt、STFT実描画範囲0.012288〜0.184320秒を使用し、全小図のラベル・目盛りと同Targetの色軸を統一した。描画修正に伴う学習・物理計算・音響誤差再計算は0。初回の外部中断24attemptと未確定の追加計算量は[実行復旧記録](Phase1/CaseA/map_8targets_network_depth/experiments/depth128_20261218_v1/EXECUTION_RECOVERY.md)に別計上した。

<!-- issue32:begin -->
2026-12-19 Issue #32：[Case A・MAP8音の長期学習/warmup比較](Phase1/CaseA/map_8targets_warmup_budget/README.md)。72run・1,179,648学習音・9,288独立評価を完了。同run4096/8192/16384を比較し、A4096の24runは#30と完全一致。最小のFinal8音平均はwarmup256・4096の0.150241。T1の固定誤差MAP・候補分布、全条件の保持/音響特徴量、48スペクトログラムとモデル再生監査を保存。
<!-- issue32:end -->

2026-12-19 Issue #33：[MAP8音・行動写像と発声不一致比較](Phase1/CaseA/map_8targets_action_mapping_voicing/README.md)。72新規runと24既存run、保存データによるCritic診断・比較図・監査。

2026-12-19 Issue #34：[MAP8音・学習後半の方策安定化](Phase1/CaseA/map_8targets_policy_stabilization/README.md)。Dの完全な2048試行状態を利用し、4条件96runを継続学習・比較。

2026-12-21 Issue #35：[MAP8音・外力探索下限拡張](Phase1/CaseA/map_8targets_fe_lower_bound/README.md)。既存E2を参照し、新条件24runを独立学習・比較。

2026-12-21 Issue #36：[MAP8音・SAC/TD3/PPO比較](Phase1/CaseA/map_8targets_algorithm_comparison/README.md)。既存SAC D/E2を参照し、TD3/PPO各24runを比較。

Issue #37 [Case A・目標条件付きSAC（2音・8音）](Phase1/CaseA/map_8targets_gcrl/README.md)

Issue #38 [Case A・単音TD3の探索抑制と発声制御値の比較](Phase1/CaseA/map_8targets_td3_stabilization/README.md)
