# Issue #35・容量整理

2026-12-21、E2-lowは不採用となり、今後はIssue #34のE2を基本条件とする。Issue #35の原データ286ファイル（615,253,594 bytes、約586.75 MiB）をユーザー指示により削除した。

- [削除manifest](deletion_manifest.json)：旧パス、新パス（削除はnull）、分類、理由、元容量、SHA256。
- [整理後監査](retention_audit.json)：保持値、図・リンク、旧成果hash、実際の削減容量。
- [整理後の保持inventory](retained_inventory.json)：保持ファイルの現時点の容量・SHA256。

[REPORT](../../REPORT.md)、計算条件、全比較集計CSV、独立評価履歴、音響特徴量、比較図52枚（うち16枚は既存E2参照）、実行コードsnapshot・検証記録を保持。計算時のmanifest、PLAN、各run summary/hash、artifact_inventory、図manifestは原本のまま。原本の削除済みパスは履歴として扱う。REPORT・実行方法・Issue35目的READMEだけを現在の保存状況に更新。

E2-lowの生波形・全候補・学習モデル・Replayは再計算が必要なデータとして削除済み。保持CSVの集約図は再描画可能。以前の研究成果および共有ファイルは変更しない。Git履歴には削除前のファイルが含まれ得るため、作業ツリーの容量削減とGitオブジェクト領域の容量は別である。
