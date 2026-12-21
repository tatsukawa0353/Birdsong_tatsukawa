# 実行・復旧・容量確認（整理後）

Issue #35は計算・集計・図生成・監査まで完了済み。E2-lowは不採用とし、2026-12-21にユーザー指定でモデル/Replay/全候補・全更新履歴/波形を削除した。計算当時の設定と実行情報は[PLAN](PLAN.md)、[manifest](manifest.json)、[起動記録](launcher.json)、[ログ](run.log)、[計算完了時の監査](final_audit.json)に残る。実行当時のチェックポイントを必要とする再開コマンドや波形/traceに依存する全後処理は利用できない。

[REPORT](REPORT.md)から集計CSV・既存図を閲覧できる。[整理記録](maintenance/20261221_cleanup/README.md)に削除と保持の範囲を記載する。学習曲線・集約比較図は保存済みCSVから描画できる。

計算当時の候補表gzipの内容一致と容量検査は[candidate_compression_audit](candidate_compression_audit.json)、[capacity_complete](capacity_complete.json)に記録されている。gzip本体は削除対象に含まれる。

Git履歴は書き換えていない。commit/push前のstage・未push blob容量確認はリポジトリ直下で以下を実行できる。

```sh
git diff --cached --raw --no-abbrev | awk '{print $4}' | git cat-file --batch-check='%(objectname) %(objecttype) %(objectsize)' | awk '$2=="blob" && $3>=99614720'
git rev-list --objects '@{u}..HEAD' | git cat-file --batch-check='%(objectname) %(objecttype) %(objectsize) %(rest)' | awk '$2=="blob" && $3>=99614720'
```
