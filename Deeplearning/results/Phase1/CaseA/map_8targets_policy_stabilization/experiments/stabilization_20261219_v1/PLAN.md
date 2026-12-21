# Issue34・MAP8音の学習後半安定化

#33 Dの4096試行24runを読取専用参照。#33全24runの2048時点state_02048.ptが残っている。学習済み重みのみではなく、NN/target/全optimizer/Replay/Python・NumPy・Torch・action・env RNG/試行と評価カウンタ/全履歴/選択状態を読込復元し、元checkpointのsignatureと保存2048評価signature・trace/curveを厳密照合する。完全一致の場合のみ96分岐で再利用。1〜2048は共通、物理学習196608候補と17×96独立評価を節約。2049〜4096の新規候補196608、独立評価16×96=1536。全条件4096、33評価。実効設定・対数写像・Jβ・共通E_totalはDと同じ。

E1/E2目標entropy最終値-4.5/-6、Actor LR3e-4。L1/L2 Actor LR最終値1e-4/3e-5、target_entropy -3。n=学習候補数、clip((n-2048)/1024,0,1)で線形補間。3072以後保持。SAC.train直前に目標entropy、標準共通LR更新直後にActorのみLR設定。Critic/alpha LR3e-4・温度自動学習固定。実効param_group LRと目標entropyを全更新hookで監査。保存再開時にschedule値も検証。seed/target別の任意切替なし。端点0,256,2048,2049,2560,3072,4096で実Replayを用いた隔離単体更新、物理なし。実物理8候補×5条件とL2中断→復元8候補（48候補、6評価）でD prefix後の既存trace一致と復旧一致を確認。別会計。再利用済み過去runは変更しない。

96runをTarget/seedごと4条件交互にキューし、最大28 worker・各1thread。nohup+setsid永続実行。1024試行ごと保存、SIGTERM安全保存。各runは同一D prefixから独立に分岐。scopeはE1/E2/L1/L2のみ、組合せ・追加スイープなし。保存済みDと全新規runのFinal/Selected、posthoc評価minE、学習bestE/J、初到達/終盤9点、対応seed差、α/entropy/全LR/tanh前後行動分布・候補区間比較。Dとprefixの未保存LR実測は固定仕様として明記する。Criticは#33固定候補・MAPおよびD診断を再利用。新モデルQ推論のみ、MAP再計算なし。特徴量は波形hashで再利用。新規Final/Selected独立再生、prefix Selectedは保存model/audio/metrics一致で監査し重複物理評価を省く。

学習終了後に自動集計・80スペクトログラム（D16リンク、新64）、全小図軸/目盛46pt、実STFT時間・同Target PSD参照/色域、学習曲線33点、全seed・平均±標本SD・schedule/方策分布、誤差/制御/特徴量/保持/Critic比較図、REPORT・最終監査とinventory。保存値を使う。完了済みrun/旧成果/PLAN/manifest不変。判断は全8音共通条件、全24run≤.10・全seed合格Target数。3seed探索的結果で別seed検証必要。commit/pushなし。
