# Issue29：Case A・逐次増減量制御の事前計画

2026-12-01 JST。Issue29本文をissue_snapshot.jsonに保存する。条件/seed/予算を結果を見る前に固定し、正式12runの再始動、差替え、追加調整をしない。新規保存先はCaseA/incremental_control。既存#23/#26と全成果・物理コードは読み取り専用。

## 物理・Target・報酬

#26の保存Target（10000sample/50kHz/0.20s）を同じhashで使用。来歴の[41e6,35e6,3.4e6,300000,49000]は監査・図の参照だけに使い、学習・初期化・行動補正には渡さない。環境は波形のみを取得し、右ε35e6/f0=49000は問題指定の固定値を使う。元model.py/native/model.cpp/libraryを変更しない。CaseA α_r=β_r=0、dt1e-7、x0=.02cm/D=.01。各音は状態4成分/全遅延履歴0、フィルタ新規初期化、20×.01sの従来16次lowpass/decimation。音の途中の制御は全て一定、前音の振動状態は引き継がない。

E_spec/E_envは元distance関数。J=.75E_spec+.25E_env、E_total=E_spec+E_env、2倍補正・追加罰則・voicing bonusなし。持続proxyは末尾20ms std/Targetpeak>.05、無音判定は従来distance。数値失敗は既存SumOneEnvと同じゼロ埋め診断波形、J/E_total=1e6、finiteな元E_spec/E_envを観測へ返す。BもこのJの差を用いる。非有限の誤差/観測/報酬、元#26と同じ勾配/重み/Adamの数値停止条件ではrunを失敗保存し、勝手な代替観測・救済・再学習は行わない。

## 制御と状態

Actor3出力a∈[-1,1]にΔ=[625000,37500,250000]を乗じ、直前θ=(ε_l,ps,f0_l)へ加え全体範囲にclipする。範囲はε25–50M、ps2.5–4M、f049000–800000（A1/B1）または49000–1e7（A2/B2）。Δの絶対量は同一。境界clipを保存する。Replayには実際に環境へ渡した増減量コマンドaのみを保存し、絶対制御・実増減・clipを別欄に記録する。

観測6D=[現在θの条件内[-1,1]正規化3値, 現在E_spec, E_env, t/64]、誤差の再定義/正規化なし（ネット入力のfloat32化のみ）。episodeは64行動、良好な途中解で終わらない。64stepはterminated=True/truncated=False、終端bootstrapなし。毎episodeの初期音を1回生成し、その後は直前θと誤差のみを引継ぐ。

初期値はPCG64(290026+seed)で64×3の正規化連続一様配列を事前生成する。学習乱数・action_space乱数と独立、同一seedの4条件で配列を共有し、各範囲に写像。A/Bの同一範囲では全64初期値が完全一致する。SB3は最後の4096番目にもautoresetを呼ぶが、存在しない65episode目の初期音/初期乱数は消費しない。この最終autoresetだけ有限な終端観測をそのまま返し、次行動は拒否する。Replayの最終next_obsはSB3 terminal_observationで保存し、done=1/timeouts=0を検査する。

A1/A2はr=-J_next、B1/B2はr=J_current-J_next。gamma1でBの環境returnはJ0-J64。Replay rewardのfloat32丸めと、SACのentropy項は別に記録する。報酬の改善量clip、終端bonus、追加scaleは導入しない。

## 学習・評価の固定設定

SACのみ、隠れ層Actor/Critic128×128（ReLU）、全3LR3e-4、auto_0.01/target_entropy=-3、batch32/buffer50000/warmup16/gamma1/train_freq1/gradient_steps1/tau.005/target_update1/CPU各1thread。#26の実効設定全項目を照合し、観測6Dに伴うActor入力6/Critic入力9だけを区別する。12run=4条件×seed0/1/2、各4096行動/64episode。全正常終了なら学習音49152、reset初期音768、各optimizer4080更新/run。途中停止・失敗runも含めて保存し、条件を選別しない。

独立評価は0,512,...4096の9点で、各条件範囲の中点からdeterministic Actorで64step（初期音を含み65音）。checkpointは全更新後に保存・評価する。学習器・policy/optimizer/Replay・global/action RNG・初期列cursor・training envの署名を評価前後で一致検査し、policy modeも復元する。主結果Finalは4096 Actorの中点rollout終端。Selectedは9点の終端Jの最初min、posthocは終端E_totalの最初min。学習候補minJとrollout途中minJ（step0を含む）は別に集計する。

最終Actorをさらにf0範囲の10%/90%から各64step評価、ε/psは中点。広域A2/B2は制限域中点f0=424500からも追加評価し、主結果と混ぜない。全てTarget値を使わない初期値。代表例はseed1・中点。3seed平均と標本SD ddof1、失敗は完了seedへの置換なし。チェックポイント間を補間して到達時刻を断定しない。

## 事前検査と保存

syntheticで±1/0、3変数の上限、clip、引継ぎ、64終端、Replay、初期列、A/B報酬とtelescopingを検査する。標準SACと監査SACを4条件×128stepずつ比較し、全学習器/Replay/RNGの一致と評価の非干渉を検査（native音0）。native oracleは独立Aインスタンス2音で保存Targetと完全一致、元係数/右音響0/zero resetを確認（学習非使用）。native smokeは4条件×seed991×64学習行動、各初期音1と独立評価0/64の2rollout、全checkpointの別インスタンス再生を確認する。本計算の12runには数えない。

正式正常終了の会計：49152学習音+768初期音+108中点rollout×65=7020評価音+30補足rollout×65=1950音。独立再生は全108checkpoint/中点と30補足を別プロセス・新環境で再実行（8970音）。事前oracle2+smoke780+smoke独立再生520=1302音は別会計。synthetic処理にはnative0。各音2M native step、失敗時は実完了blockと試行blockを区別し、実時間/CPU時間も記録する。

全学習/初期値/更新ログは圧縮して無間引き。9checkpoint/run、65点の全評価制御/誤差/コマンド/音hashを保持。各rolloutの初期/終端/途中最良の生音を保存し、全65音の重複大量保存はしない。必要な中間音は凍結source・制御・hashで再生可能。Final/Selected/posthocは同じcheckpointへの参照を使い、同じ重みを複製しない。Target、全評価終端、training_best WAVは共通Targetgain。監査再生の重複波形は一致結果を保存し、同じ生音を再保存しない。

図は共有plot_style.context、SciencePlots/STIXGeneral/cm/46,30,29pt/4pt実線、薄いSD、上部title/gridなし、実測step0を含み平滑化/間引きなし。4条件共通色。学習終端E_totalと成分/J、各seed、全seedの低/中/高episode軌跡と広域共通初期値、Target最上段のFinalスペクトログラム/波形・包絡を集約図にする。Target参照水平線は制御軌跡図だけ。旧#26のA/B曲線・値は再学習せず別評価法と明記して参照する。

範囲の差は相対刻み(33.3%対2.51%)・初期分布も含む。旧絶対値制御との差は観測/episode構造も含むため、増減制限だけの因果効果としない。3seed・単一Target・4096行動の予備検証として成功/失敗をそのまま報告し、Case B・波形内時変・実録音・f0二値化を追加しない。commit/push/Issue更新は行わない。
