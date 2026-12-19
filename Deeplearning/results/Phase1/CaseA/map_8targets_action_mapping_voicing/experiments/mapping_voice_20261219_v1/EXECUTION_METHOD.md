# 実行と復旧

#32のnohup+setsid方式を継承する。2026-12-19のホスト確認ではlogind KillUserProcesses=false、Linger=no。サーバ設定の変更なし。最大28 worker、各1 thread。起動PID・コマンドはlauncher.json、状態はjob_progress.json、ログはrun.log。

リポジトリ直下（Deeplearningの親）で、計算プロセス終了を確認したうえで以下を実行できる。

```sh
Deeplearning/.venv-rl/bin/python -m Deeplearning.issue33_run launch --workers 28
```

完了済みrunは既存summary.jsonを用いる。途中runはlatest.jsonのSHA256付き状態から再開する。SIGTERM試験では更新開始後の中断を連続実行と照合した。計算中の失敗・中断時は状態と記録を確認してから再開する。

全72run終了後に後処理だけが停止した場合は、次のコマンドで保存データから再開できる。同一hashの既存図を再利用し、新規runの再生監査は記録済みのものを再利用する。特徴量は波形hashで再利用する。

```sh
Deeplearning/.venv-rl/bin/python -m Deeplearning.issue33_run launch --workers 8 --post-only
```

コード修正が必要な場合は原本manifest/実行source snapshotを保持し、修正前後のhashを別記録として保存する。学習条件を変更しない。
