# 実行・復旧・容量確認

サーバ32 CPU、251GiB RAM、他の計算なしを起動前確認。24独立runを24 worker・各1threadで実行。前回のnohup+setsid方式、logind KillUserProcesses=falseを確認。短いno-opプローブが親終了後にPPID1・独立SID・TTYなしで継続した。設定変更なし。

[起動記録](launcher.json)、[進捗](job_progress.json)、[ログ](run.log)。各runのprogress.jsonとSHA256付きrestart/latest.jsonで進捗・再開状態を確認する。

リポジトリ直下（Deeplearningの親）で、先行プロセス停止を確認後、再開：

```sh
Deeplearning/.venv-rl/bin/python -m Deeplearning.issue35_run launch --workers 24
```

全24run学習終了後に後処理だけ停止した場合：

```sh
Deeplearning/.venv-rl/bin/python -m Deeplearning.issue35_run launch --workers 8 --post-only
```

既存完了run、再生監査、波形hash一致の特徴量を再利用する。変更が必要な場合は元のPLAN/manifest/実行source snapshotを保持し、修正前後hashと理由・復旧内容を別記録にする。

## Git容量

候補表は直接candidate_scores.csv.gzに可逆圧縮する。元CSVのバイト数・SHA256・全行数と展開結果をcandidate_compression_audit.jsonに記録。前回の生CSVをローカルに保持し、Git管理済gzipと展開バイト一致を確認。今回の新規生CSVは作らない。capacity_preflight.json、capacity_final.json、capacity_complete.jsonで全成果・変更予定ファイル・stage・未push blobを95MiB未満で検査する。

ユーザーがcommit/pushする直前もリポジトリ直下で確認できる（出力があれば該当blobを調査する）。

```sh
git diff --cached --raw --no-abbrev | awk '{print $4}' | git cat-file --batch-check='%(objectname) %(objecttype) %(objectsize)' | awk '$2=="blob" && $3>=99614720'
git rev-list --objects '@{u}..HEAD' | git cat-file --batch-check='%(objectname) %(objecttype) %(objectsize) %(rest)' | awk '$2=="blob" && $3>=99614720'
```

Git履歴の変更、LFS導入、commit/pushは行わない。
