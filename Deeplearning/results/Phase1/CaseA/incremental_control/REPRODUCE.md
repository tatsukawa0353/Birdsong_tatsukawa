# 再現とオフライン監査

リポジトリ親から `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/birdsong-mpl Deeplearning/.venv-rl/bin/python -m Deeplearning.issue29_report audit` を実行する。このauditは保存物のみ読み、新規音を生成しない。

学習の実行順はprepare setup→tests synthetic→prepare oracle→tests smoke/replay→prepare freeze→training→analysis tables/replay/protection/accounting→figures all→report finalize。完了済みrun/実験は上書き・再始動しない。物理再生のanalysis replayは8970音を生成するため、既存の完了監査を読み取り確認する際には再実行しない。

新たな再現計算は別checkout/別出力先で実験IDを区別する。manifestにsource/library/probe/Target/PLAN/初期乱数列のhashとversionを固定。executed_sourcesは学習時、analysis_sourcesは集計/描画時のsource。checkpointは推論用のpolicy/target-Critic/entropy重みで、optimizer/Replayの完全再開形式ではない。各音はnative state/delay/filterをリセットし、隣接音の振動状態を引継がない。

Targetは既存domain_diagnosticsのNPZを参照し、target_provenanceに来歴を保存した。全学習音を保存する代わりに制御・誤差・音hash・全ログを保存し、評価の初期/終端/途中最良と学習最良のrawを保持する。モデルの相対リンクと元checkpointを一緒に保存する。
