# Case B：右ε拡張・T3候補8条件

2026-11-30。物理計算8音のみ。正式T3と探索域は未確定、強化学習0。

- [REPORT](REPORT.md)：全結果、候補C3/C7の理由、共通周期と右側の高次成分の区別。
- [8条件スペクトログラム](figures/spectrograms_8.png)：行p_s=2.5e6/3e6、列右ε=8e7/1e8/1.2e8/1.4e8。
- [旧T3との同一基準比較](figures/spectrograms_with_existing_T3.png)、[左右周波数](figures/labial_frequencies.png)。
- [設定](config.json)、[全指標CSV](metrics.csv)、[候補評価](candidate_assessment.csv)、[周波数の補足](frequency_evidence.json)。
- [WAV](audio/)、[生データ](raw/)、[描画設定](figures/display_settings.json)、[実行ソース](executed_sources/)。
- [保持・数値監査](audit.json)、[再描画監査](redraw_audit.json)、[成果hash](hashes.json)。

C3は視覚評価用の第一候補だが、左右の完全な波形は約0.87 kHzの共通周期を持つ。右主要成分約1.73 kHzを独立した基本周波数と誤解しない。正式なTargetはユーザーの図確認後に決める。
