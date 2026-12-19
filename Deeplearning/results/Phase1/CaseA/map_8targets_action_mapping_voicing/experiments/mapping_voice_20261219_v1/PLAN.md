# Issue #33・事前計画

Aは#32 warmup256・4096保存点24run。Bは対数写像、Cはβ=.2の発声不一致ペナルティ、Dは両者。各8 Target×3 seedの72新規run、4096試行、warmup256、3840更新、独立評価33点。最大294912学習音・2376独立評価音。Aは既存prefixのみ利用。物理・音響・SAC実効設定は#32を継承。対数写像はf0_l=49000*(800000/49000)^((a+1)/2)、逆写像あり。他の2軸は線形。E_total=E_spec+E_env、J0=.75E_spec+.25E_env、Jβ=J0+.2|V_target−V_generated|。末尾1000samplesのAC標準偏差/Target peak>.05、数値異常なし。失敗は従来の1e6罰則。β確認は保存#32全trace・全保存点・2936 MAP、持続候補順位と非持続報酬尺度を確認する。βの追加調整なし。

各run独立初期化、同seed正規化初期乱数列を全条件照合、同写像の初期物理結果を照合。教師・oracle・診断データ注入なし。Finalは最後の更新後、Selectedは33評価中最初のmin学習目的、posthoc minEと学習候補bestは別表。1024試行ごとにReplay/RNG/optimizer/NN/entropyを原子的保存、SIGTERM再開検証。短いB/C/D各272候補とDの中断復旧272候補は事前検証として別会計。新規runのFinal/Selected 144音のみ独立再生、Aの再生監査・特徴量は既存値を使用。

Critic候補は事前固定。#30の2層、#31の3/4層、#32の全warmupから初期/学習後の持続/非持続別にE_total最小・中央値・最大の実測点、保存Final/Selectedと#32学習best、T1全2936独立MAP。物理座標重複は統合し由来を記録、oracle含有/除外を区別。全保存Final/SelectedモデルとB/C/Dモデルに対し固定観測、対応逆写像と実測報酬でQ1/Q2/minQを評価。1step終端・bootstrapなし。候補の追加物理計算なし。有限プールの選択偏りと回顧診断の限界を考慮する。

72runを最大28 worker・各1threadで実行。#32のnohup+setsid永続実行方式を再利用。計算後自動集計、特徴量、モデル再生、Critic、64枚の2×2スペクトログラム、集約比較図、REPORT、既存hash/リンク監査、会計。図は#32の28×26inch・軸/目盛46pt・両軸全小図・STFT実座標・同Target共通PSD/色軸。曲線全33点と個別seed、標本SD、共通plot_style、無平滑化。失敗は記録し、完成runを再実行しない。後処理のみ再開可能。commit/pushなし。
