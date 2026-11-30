# 右ε拡張の物理診断・事前計画

2026-11-30 JST。指定C1–C8のみ各0.20秒計算する。強化学習・追加探索・Target確定・commit/pushは行わない。
既存Target・物理モデル・学習環境・学習成果を保持。保存先はCase B target_diagnostics内の新実験ID。
初期4状態/遅延履歴/フィルタ0、dt1e-7、元AudioDecimatorを使用する。独立wrapperのみ右ε上限1.4e8と右f0=49000を許す。
既存probeは読み取り観測専用で、実ロードlibraryのbird_advanceだけが物理状態を進める。
全native stepでfinite/極値/統計/出力分解誤差を検査し、20block毎に実メモリの制御と固定係数を確認する。
native音圧、50kHz音声、50kHz左右状態/source/output/feedback、native全stepのblock統計を保存する。
持続proxy・左右変動proxy・entropy・PSDピーク数はissue27f_prepare.featuresをそのまま使用する。
周波数は末尾0.10秒の変位/速度のHann periodogram(10Hz bin)と自己相関で評価する。主ピークは各信号の最大PSDの10%以上、prominence1%以上。
周波数分解能10Hzを超える精度や単一f0の存在を仮定しない。音響倍音と右ラビア基本振動を区別する。
旧T3は保存NPZを読み取り比較し再計算しない。従来display_psdのBlackman-Harris24.576ms/75%overlapを維持する。
全9音共通の旧T3 full-band最大PSD基準、magma、[-40,0]dBを基本とし、上側飽和があれば共通上限を5dB刻みで拡張する。
集約比較図のみをplot_style.context()と46/30/29pt、4pt実線で作る。候補提案は左右の持続・周波数差・視覚的明瞭さと帯域化を総合判断する。
正式Targetは未確定のまま結果報告で終了する。
