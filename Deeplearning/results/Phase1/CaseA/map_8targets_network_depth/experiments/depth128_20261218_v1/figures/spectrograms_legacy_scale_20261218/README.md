# Target別スペクトログラム（文字比率・時間範囲の改訂版）

保存波形と保存誤差だけから描画。学習・物理計算・音響誤差の再計算0。
前期 `kashika_10*10_2.py` の12×12 inch・軸46pt/目盛46ptを参照し、2×2全体を28×26 inchにした。
全小図に両軸ラベル・数値目盛。横軸は元のSTFT座標の0.012288〜0.184320 s。左右余白と時刻移動なし。
同じTargetの全構造・seed・Final/SelectedでTarget最大PSD参照、magma、−70〜10 dBを共用。

| Target | 2層 Final | 2層 Selected | 3層 Final | 3層 Selected | 4層 Final | 4層 Selected |
|---|---|---|---|---|---|---|
| T1 | [final](T1_depth2_final_spectrogram_2x2.png) | [selected](T1_depth2_selected_spectrogram_2x2.png) | [final](T1_depth3_final_spectrogram_2x2.png) | [selected](T1_depth3_selected_spectrogram_2x2.png) | [final](T1_depth4_final_spectrogram_2x2.png) | [selected](T1_depth4_selected_spectrogram_2x2.png) |
| T2 | [final](T2_depth2_final_spectrogram_2x2.png) | [selected](T2_depth2_selected_spectrogram_2x2.png) | [final](T2_depth3_final_spectrogram_2x2.png) | [selected](T2_depth3_selected_spectrogram_2x2.png) | [final](T2_depth4_final_spectrogram_2x2.png) | [selected](T2_depth4_selected_spectrogram_2x2.png) |
| T3 | [final](T3_depth2_final_spectrogram_2x2.png) | [selected](T3_depth2_selected_spectrogram_2x2.png) | [final](T3_depth3_final_spectrogram_2x2.png) | [selected](T3_depth3_selected_spectrogram_2x2.png) | [final](T3_depth4_final_spectrogram_2x2.png) | [selected](T3_depth4_selected_spectrogram_2x2.png) |
| T4 | [final](T4_depth2_final_spectrogram_2x2.png) | [selected](T4_depth2_selected_spectrogram_2x2.png) | [final](T4_depth3_final_spectrogram_2x2.png) | [selected](T4_depth3_selected_spectrogram_2x2.png) | [final](T4_depth4_final_spectrogram_2x2.png) | [selected](T4_depth4_selected_spectrogram_2x2.png) |
| T5 | [final](T5_depth2_final_spectrogram_2x2.png) | [selected](T5_depth2_selected_spectrogram_2x2.png) | [final](T5_depth3_final_spectrogram_2x2.png) | [selected](T5_depth3_selected_spectrogram_2x2.png) | [final](T5_depth4_final_spectrogram_2x2.png) | [selected](T5_depth4_selected_spectrogram_2x2.png) |
| T6 | [final](T6_depth2_final_spectrogram_2x2.png) | [selected](T6_depth2_selected_spectrogram_2x2.png) | [final](T6_depth3_final_spectrogram_2x2.png) | [selected](T6_depth3_selected_spectrogram_2x2.png) | [final](T6_depth4_final_spectrogram_2x2.png) | [selected](T6_depth4_selected_spectrogram_2x2.png) |
| T7 | [final](T7_depth2_final_spectrogram_2x2.png) | [selected](T7_depth2_selected_spectrogram_2x2.png) | [final](T7_depth3_final_spectrogram_2x2.png) | [selected](T7_depth3_selected_spectrogram_2x2.png) | [final](T7_depth4_final_spectrogram_2x2.png) | [selected](T7_depth4_selected_spectrogram_2x2.png) |
| T8 | [final](T8_depth2_final_spectrogram_2x2.png) | [selected](T8_depth2_selected_spectrogram_2x2.png) | [final](T8_depth3_final_spectrogram_2x2.png) | [selected](T8_depth3_selected_spectrogram_2x2.png) | [final](T8_depth4_final_spectrogram_2x2.png) | [selected](T8_depth4_selected_spectrogram_2x2.png) |

[入力hash・描画設定・機械検査](render_manifest.json)。
