# 実行・復旧・容量確認

サーバ32 CPU・251GiB RAM、他の計算なしを起動前確認した。TD3/PPOを交互にキューし、最大28 worker・各1thread。nohup+setsidで端末から分離。logind KillUserProcesses=falseと親終了後のプローブ継続を確認した。

[起動記録](launcher.json)、[進捗](job_progress.json)、[実行ログ](run.log)。各runのprogress.jsonで試行数・optimizer更新を確認。restart/latest.jsonはSHA256付き完全状態。PPOでは128step rollout収集と全更新終了後だけcheckpointを公開する。中断要求は安全境界まで進めて保存する。

リポジトリ直下（Deeplearningの親）で、先行プロセス停止を確認してから再開する。

```sh
Deeplearning/.venv-rl/bin/python -m Deeplearning.issue36_run launch --workers 28
```

全48run終了後に後処理だけ停止した場合は保存結果から再開する。

```sh
Deeplearning/.venv-rl/bin/python -m Deeplearning.issue36_run launch --workers 8 --post-only
```

完了済みrunと再生監査・波形hash一致の特徴量を再利用する。コード修正が必要な場合は原本PLAN/manifest/source snapshotを保持し、変更前後hashと理由を別記録に残す。

## Git容量

全候補表を直接candidate_scores.csv.gzに可逆圧縮し、展開バイト数・SHA256・全行数をcandidate_compression_audit.jsonに記録。生CSVを作成しない。capacity_preflight.json、capacity_final.json、capacity_complete.jsonで全新規/変更予定ファイル、stage、未push blobの95MiB未満を検査する。

commit/push前にリポジトリ直下で以下も確認できる。

```sh
git diff --cached --raw --no-abbrev | awk '{print $4}' | git cat-file --batch-check='%(objectname) %(objecttype) %(objectsize)' | awk '$2=="blob" && $3>=99614720'
git rev-list --objects '@{u}..HEAD' | git cat-file --batch-check='%(objectname) %(objecttype) %(objectsize) %(rest)' | awk '$2=="blob" && $3>=99614720'
```

Git履歴書換え、LFS導入、commit/pushは行わない。

## 2026-12-22の図表示改訂

完了済みのIssue #36の学習・集計は保持済み。現行図は保存CSVと保存画像だけで再描画する。リポジトリ直下で次を実行する。

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/issue36-mpl Deeplearning/.venv-rl/bin/python -m Deeplearning.issue36_figures
```

旧実行時manifest・source snapshotは原本を保持する。現在の描画プログラムは表示改訂版であるため、旧固定source hashによる全学習・後処理再開とは区別する。[現行図](figures/README.md)。
