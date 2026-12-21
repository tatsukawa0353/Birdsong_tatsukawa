# 実行方法と復旧

前回と同じnohup+setsidで起動する。サーバ32 CPU・251GiB RAM、他の計算なしを確認。最大28 worker、各1thread。logind KillUserProcesses=falseを確認し、今回の独立プローブも親起動終了後にPPID1・独立SID・TTYなしで実行。サーバ設定変更なし。

[起動記録](launcher.json)、[進捗](job_progress.json)、[ログ](run.log)、各runのprogress.jsonを参照。4条件を交互にキューする。全runはDのhash照合済み2048状態を起点に独立分岐し、2049以降を計算する。完了runは再計算しない。

リポジトリ直下（Deeplearningの親）で、先行ジョブの停止を確認後、計算再開は以下。latest.jsonのSHA256照合済み状態を使用。

```sh
Deeplearning/.venv-rl/bin/python -m Deeplearning.issue34_run launch --workers 28
```

全96run終了後に図や集計の失敗があった場合は保存済み結果から後処理だけを再開する。

```sh
Deeplearning/.venv-rl/bin/python -m Deeplearning.issue34_run launch --workers 8 --post-only
```

元PLAN/manifest/実行ソースsnapshotは保持する。後処理のコード修正が必要な場合は修正前後hashと理由を別記録に保存する。
