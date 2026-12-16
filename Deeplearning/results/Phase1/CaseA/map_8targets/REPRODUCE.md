# 再現・オフライン監査

親ディレクトリから `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/birdsong-mpl Deeplearning/.venv-rl/bin/python -m Deeplearning.issue30_report audit` を実行する。保存物だけを読み、新規音・学習・元成果の変更は行わない。

実行順はprepare setup/stage_a→tests mapping/baseline/smoke/replay→prepare freeze→training→analysis tables/replays/features→figures all→report finalize。事前修正の旧smoke/ソース/ログも保存。完了/失敗runは重複実行せず、未完了を上書きしない。独立replaysは96native音を生成するので、保存結果の確認には読み取りauditを使う。

新規の再現計算は別checkout/別実験IDで行う。既存manifest/PLAN/source snapshotを書き換えない。推論checkpointはpolicy/target-Critic/entropyで、完全なoptimizer/Replay再開形式ではない。Target/seed間で共有学習はせず、GCRL入力を追加していない。各0.20sのnative状態・遅延・フィルタはゼロから。

旧MAP/raw音声は未取得で8点散布図のみ。旧音響スクリプトはASTで関数/定数だけを抽出し、main処理は呼ばない。HNR/SCIの不明値はstatusとともに空欄。解析ソースと旧定義のhashはlegacy_provenance/analysis_sourcesを参照する。
