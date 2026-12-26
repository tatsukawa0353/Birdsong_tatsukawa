# Case A — 共有方策による目標音学習

[Issue #37 実験条件](experiments/shared_20261225_v2/PLAN.md) · [実行状況](experiments/shared_20261225_v2/job.json)

完了後は同実験内の REPORT.md と audit.json を参照。v1 は集計実装前の事前試験のみ。

## 実行と再開

Deeplearning で実行。動作中は排他制御。完了runはスキップ。モデル・optimizer・Replay・乱数を含む再開状態はGit対象外の .issue37-work/shared_20261225_v2 以下。各512候補/音で更新し、workerにSIGTERMを送ると現在の割当ブロック終了後に保存して停止。全worker終了後に同じrunコマンドで再開する。強制終了の場合は直近の保存以後の試行を再実行する可能性がある。

```bash
cat results/Phase1/CaseA/map_8targets_gcrl/experiments/shared_20261225_v2/*/progress.json
tail .issue37-work/run.log
PYTHONPATH=.. MPLCONFIGDIR=/tmp/mpl37 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup setsid .venv-rl/bin/python -u -m Deeplearning.issue37 run </dev/null >>.issue37-work/run.log 2>&1 &
```

初期評価後4候補/音、以降128候補/音ごとに進捗を更新。exit.jsonは学習終了コード。全6本成功時にFinal再生、表、描画、REPORT、監査を順に実施しaudit.jsonのpassedを確認する。
