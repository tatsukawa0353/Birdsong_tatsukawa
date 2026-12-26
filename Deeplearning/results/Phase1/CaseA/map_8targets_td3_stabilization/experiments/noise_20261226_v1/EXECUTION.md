# 実行手順

Deeplearning 以下で実行。PIDは [launcher.json](launcher.json)、ログは同階層の run.log。親は端末から切り離し、24 worker、各CPUスレッド1。T1〜8×各3 seed、C→D→Aの投入順。監査を通過した同じ学習ソースを使用する。

```bash
cd results/Phase1/CaseA/map_8targets_td3_stabilization/experiments/noise_20261226_v1
cat job_progress.json
tail run.log
rg '"step":' runs/*/*/*/progress.json
```

学習再開と後処理専用のコマンドはそれぞれ以下。実行中は排他制御。Deeplearningから実行する。

```bash
PYTHONPATH=.. .venv-rl/bin/python -m Deeplearning.issue38_run launch --workers 24
PYTHONPATH=.. .venv-rl/bin/python -m Deeplearning.issue38_run launch --workers 8 --post-only
```

停止が必要なときはjob.json記載の親の子プロセスを確認し、実行中の学習workerだけにSIGTERMを送る。各workerは次の区切りで状態を保存し、親は後続ジョブをキャンセルする。親および全worker終了後に再開する。完了summaryは再学習しない。正式な状態は .issue38-work/noise_20261226_v1/noise_20261226_v1/条件/Target/seed/ の latest.json に従う。通常1024ごと、正常中断時は処理中のブロック完了後。異常終了時は失敗の原因・余分な試行と評価を照合し、直前の正常状態から復旧する。推論モデルからの学習再開は禁止。

全72本が揃ったらexecution.json、再生監査、集計、作図、REPORT.md、audit.json、容量監査を自動実行する。事前試験の最初の中断は実装編集中のhash不一致による。事前試験914音は正式結果に含めない。物理音を発生しないノイズ採取検査は別枠。モデル・Targetに変更なし。Git管理外の再開用状態はGitに追加しない。
