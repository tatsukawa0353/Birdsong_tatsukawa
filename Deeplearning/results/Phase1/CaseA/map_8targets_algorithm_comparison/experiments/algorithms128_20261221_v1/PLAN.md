# Issue36・MAP8音の手法比較（GCRL移行前）

SAC-D/E2各24runを既存#33/#34から読取専用利用。共通2048試行prefixを全24組で照合するため独立48SAC runとは扱わない。TD3/PPO各24runを独立初期化、4096候補・33独立決定論評価（0,128,..4096）。新規196608学習音、1584評価音。既存Target/hash・Case A・対数外力[49000,800000]、ε_l/ps線形、J=.75E_spec+.25E_env+.2P_voice、共通E_total=E_spec+E_env、発声proxy・数値異常処理、物理/音響・右固定設定をD/E2から継承。#35 E2-lowは不採用、参照/追加計算なし。真値・既存最良制御・診断を学習へ投入しない。

TD3はMlpPolicy 128×128 ReLU、warmup256、buffer50000、train_freq1、gradient_steps1、NormalActionNoise(0,.1)、policy_delay2、tau.005、target noise.2/clip.5。PPOはpi/vf別128×128 ReLU（旧#27のTanhから共通活性化へ統一）、warmupなし、128step rollout、epoch10、batch32、clip.2、gae.95、ent0、vf.5、advantage正規化、max_grad_norm.5、target_klなし、ortho_initとAdam eps既定。#28の旧実効設定と比較し上記変更のみ確認。全LR3e-4、gamma1。SAC D/E2の既存調整履歴・探索方式は保持。新規ハイパーパラメータスイープなし。

TD3候補はReplay buffer保存正規化行動→実行unscaleと報酬/終端を照合。stock SB3のwarmup中のノイズ処理を含む。PPO生Gaussian行動/logprob/value/報酬/開始状態をrollout格納後に照合し、環境clipと区別。1step終端でPPO return=報酬、TD3教師=終端報酬。評価は128step区切りのlearn終了後（PPOはcollectと全epoch更新後）。TD3 3840 Critic/1920 Actor更新、PPO 1280 minibatch optimizer step・内部320epoch。全optimizer実効LR/有限性と#27緊急数値停止を監査。全評価は学習状態・RNGを変えない。PPOの中断はrollout処理完了境界まで待ち、安全保存する。TD3も128区切り保存。学習モデル/target NN・全optimizer・Replay/rollout・noise・Python/NumPy/Torch/環境 RNG・カウンタを保存。1024試行ごと、最新2世代を保持。短いTD3 272候補×2（264中断）とPPO 256×2（128中断）で全履歴/学習器/optimizer/Buffer/RNGを連続実行と照合。1056学習音・12独立評価の計1068音を別会計。

同時最大28 worker・各1thread、TD3/PPO交互キュー、nohup+setsidで端末と分離。全終了後の自動集計・96音の新規model再生（別会計）、既存波形hash一致の音響特徴量再利用、Final/Selected/独立minE/学習bestE/J、対応seed差・到達/保持/候補分布/境界・真値差・会計。T6/T8/T7の時間構造は共通表示のFinal/Selectedスペクトログラムから定性的に比較し、E_totalだけで持続サブハーモニクスやジャンプ一致を断定しない。64スペクトログラム（SAC32既存リンク、新32）、28×26inch・全小図ラベル目盛46pt、STFT実描画時間、Target最大PSD色軸共有。学習曲線33点・全seed・標本SD、比較/制御/特徴量/分布図。GCRL移行候補は共通Final閾値達成数優先、同数なら8音平均を比較し、保持・計算時間・過渡構造も併読。3seed・手法別調整履歴の違いを明記。

全候補393216行は直接lossless gzip CSVで保存。展開SHA256・バイト数・行数照合、各95MiB未満、stage・未push blobを監査。旧成果/共有ファイルは保持、Git履歴変更/commit/pushなし。REPORT/図索引/最終監査/容量監査まで自動実行。
