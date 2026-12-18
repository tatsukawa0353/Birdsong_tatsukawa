# MAP8音・深さ比較の図索引

[全48枚のTarget別2×2スペクトログラム（改訂版）](spectrograms_legacy_scale_20261218/README.md)。

軸・目盛46pt、全小図に両軸と数値目盛、元STFT実時刻0.012288〜0.184320s。同Targetの全構造/seed/Final/SelectedでTarget最大PSD基準とmagma/−70〜10dBを共用する。

誤差・制御の点はseed0=丸、seed1=四角、seed2=三角。線は3seed平均、薄い帯は標本SD(ddof1)。
特徴量図のNAは未評価、SEの0*は旧gate戻り値で測定されたゼロentropyとは解釈しない。

- [baseline_final_waveform_PSD_AC.png](baseline_final_waveform_PSD_AC.png)
- [baseline_selected_waveform_PSD_AC.png](baseline_selected_waveform_PSD_AC.png)
- [T1_learning_depths.png](T1_learning_depths.png)
- [T2_learning_depths.png](T2_learning_depths.png)
- [T3_learning_depths.png](T3_learning_depths.png)
- [T4_learning_depths.png](T4_learning_depths.png)
- [T5_learning_depths.png](T5_learning_depths.png)
- [T6_learning_depths.png](T6_learning_depths.png)
- [T7_learning_depths.png](T7_learning_depths.png)
- [T8_learning_depths.png](T8_learning_depths.png)
- [final_errors_all_targets.png](final_errors_all_targets.png)
- [final_physical_controls.png](final_physical_controls.png)
- [selected_errors_all_targets.png](selected_errors_all_targets.png)
- [selected_physical_controls.png](selected_physical_controls.png)
- [final_acoustic_features.png](final_acoustic_features.png)
- [selected_acoustic_features.png](selected_acoustic_features.png)

初回の余白付き16枚は最終保存に含めない。最終整理時に既に不在だった元PNGは、メモリ上の再描画で元SHA256・容量を照合した。元データ/モデルと既存#30画像は保持。[旧→代替・容量・SHA256](../superseded_plot_cleanup.json)。歴史的figures_baseline.json/figure_audit.jsonの初回画像記録は当時の記録として改変していない。現在の図・データの整合性は[最終監査](../final_audit.json)。
