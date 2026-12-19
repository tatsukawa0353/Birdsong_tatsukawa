# Issue32・MAP8長期学習（夜間実行中）

事前監査・warmupの実行検査・実物理スモーク401音・SIGTERM中断復旧・別プロセス復元・nohup切断継続試験を通過し、72runと独立T1診断を開始した。

[固定計画](PLAN.md) / [設定](config.json) / [凍結manifest](manifest.json) / [事前検証](preflight/smoke_audit.json) / [実行方式](EXECUTION_METHOD.md)。

PIDは2654835。nohup+setsidでPPID1・独立SID・TTYなしをホストで確認済み。最大30worker、計算は各1thread。サーバ設定変更なし。

[起動記録と状態確認コマンド](launcher.json) / [進捗](job_progress.json) / [ログ](run.log)。各runのrestart/latest.jsonに検証済みcheckpointを保存する。

計算完了後、このREPORTは全結果・図・再生監査・条件の評価を含む内容へ自動更新される。現時点で完了とはみなさない。commit/pushなし。
