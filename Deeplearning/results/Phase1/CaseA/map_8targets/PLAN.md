# Issue30・前期SE MAP8音の単一音学習：事前固定計画

2026-12-16 JST。対象はCase A/map_8targets、experiment_id=issue30_map8_sac128_lambda075_v1。Issue30指定8点を全て現行モデルで新規生成し、Targetだけを変える24runとする。GCRL、転移、深さ/幅/LR/報酬/範囲の追加比較、逐次増減量制御は行わない。

## 指定Targetと物理

T1=(26M,2.6M), T2=(28M,3.2M), T3=(34M,3.2M), T4=(39M,4.0M), T5=(40M,3.6M), T6=(41M,3.4M), T7=(47M,3.3M), T8=(48M,3.0M)。全8音f0_l=49000、右ε=35M/f0_r=49000。T6は旧f0_l300000のTargetではなく、Case Bの同名IDとも別。共通IDはcaseA.map8.T1..T8。

元のnative/model.cpp/model.py/ロードlibrary/固定係数/支配式を変更しない。Case A α_r=β_r=0、x0=.02cm/D=.01、native dt1e-7、状態/遅延履歴0、0.20s/10000sample/50kHz。従来の16次15kHz低域通過と[199::200]を20×10msで連続適用し、毎episodeで物理/フィルタをリセット。各音内の全5制御は一定。

指定8Targetをrender(controls)で各1音生成し、別環境の正解actionによるoracle各1音を比較する。全8音の波形・NPZ/hash・スペクトログラム・音響特徴量・末尾持続proxy・finite/silentを記録。Targetの非有限/無音/評価不能/明らかな旧構造不一致があれば学習前に原因と実施状況を報告し、独断の差替え/範囲変更をしない。F0推定不能はTarget除外の理由にしない。

## 旧MAPと指標の来歴

参照した12/7 Notionロードマップの8点とIssue本文は一致。リポジトリにf0=49000の旧SE MAP CSV・元音声・スライド62のPDFは見つからない。f0=1e7の別CSVを49000のMAPに転用しない。今回は8点散布図とし、背景値の生成/補間/全域掃引はしない。

旧コード候補はnative10MHz・0.12s、SEは開始0s/Blackman–Harris/nperseg245760/noverlap184320、250–12000Hz、帯域PSD gate1e5、Shannon base2/log2(bin数)。保存ソースにx0=.04とフォルダ名.02等の版/設定不整合があり、実行時版の来歴を確定できない。現行0.20s/50kHzフィルタ済み音との完全な旧音声一致は未検査として扱い、差を隠さない。

旧Birdsong_HNR_index.pyの関数/定数のみAST抽出し、旧ファイルのmain/走査/書込みは実行しない。Target/Final/Selectedの同一0–.20s区間に同じSE/HNR/SCI定義を適用。50kHzから10MHzへ既存表示と同様に再標本化し、旧STFTの時間窓/周波数binを維持（情報は増えない）。HNRは10ms frame/5ms hop、AC250–3500Hz、HNR3.8dB/活動比.7/活動時間.08sの旧SCI gateをそのまま使用。F0候補と判定状態を保存し、信頼できないF0/SCIは未評価理由とともに空欄。SE0は旧gateを通過しない場合もあるため複雑性や無音と単独で同一視しない。旧定義でのF0推定は周期性の記述量で、基本周波数の一意性を保証しない。音響指標は報酬へ加えない。

## 学習はIssue22 lambda=.75のまま

一定3D絶対値Box[-1,1]制御、1episode=1action。探索ε_l25–50M、p_s2.5–4M、f0_l49000–800000の全3変数を連続探索し、f0を49000へ固定しない。環境はSumOneEnv.step/DomainEnvの写像/Constant020Env.resetを直接再利用し、Target入力以外の物理/音響・報酬・観測8Dを変えない。正解の左3制御は既存のparameter-error診断のみに使い、観測/行動写像/初期音/NN初期値/Replay教師投入には使わない。decodeで全3学習値を上書きすることを検証する。Agentの初期観測は全Target共通[-1,0,0,0,0,0,0,0]、Replayは空。

SAC/MlpPolicy、Actor/Critic128×128 ReLU、LR3e-4、batch32、gamma1、buffer50000、warmup16、train_freq1、gradient_steps1、auto_0.01/target_entropy=-3、tau.005/target_update1、CPU各1thread。標準make_agentを使い、全実効設定/初期重み/ネット形状を#22のlambda=.75/同seedと比較。#24以降のLR、局所探索、逐次増減、追加の数値閾値/gradient clip等は混用しない。finite gradient/parameter guardは#22と同一。

J=.75E_spec+.25E_env、r=-J、共通E_total=E_spec+E_env、各Target自身のpeakによる従来の損失正規化。係数和1、2倍補正なし。持続proxyは末尾20ms std/Targetpeak>.05かつ非異常。generated_silentとは区別。数値失敗のJ/E=1e6・診断ゼロ埋めは元実装を継承する。

各Target/seedは完全独立のNN/optimizer/Replay/envを作成。seed0/1/2×8=24run、各4096行動、計98304学習音。独立Actor評価0,128,...4096の33点/run=792音。中間評価は直前gradient更新後、4096は最終更新後で#22と同じ。評価/方策統計/保存の前後で学習器/Buffer/RNG不変を確認する。各optimizer4080更新/run。失敗seedの差替え/事後調整/予算延長なし。完了/失敗runは再実行せず、未完了runも上書きしない。

Final=4096Actorの音、Selected=33点の最初minJ、posthoc=最初minE_total、training_best=4096実学習候補の最初minJ。後2つは診断でFinalへ置換しない。各役割の波形・制御・誤差、Final/Selected/posthocの推論重みを保存。Target/seedのFinal/Selected/posthocモデルと学習best制御の4音/runを別環境で独立再生（96音）、全波形/誤差/制御一致を検査する。

## 事前検査と会計

syntheticで8D/1action終端/全3変数の境界・逆写像、Target正解値の非混入、rewardを検査。保存旧Targetによる新環境の128学習step+2独立評価を、既存#22 seed0の最初128件と0/128Actor/全学習器署名に照合（130native音）。これは基準再現の事前検査であり24runには数えない。

native smokeは8Target×seed0×64行動、独立0/64の2評価/run、保存4役割の再生を検査する（512学習+16評価+32再生=560音）。正式Target生成/oracleは16音。全正常時、研究98304学習+792評価+96再生=99192音、事前706音、総99898音、1音2M native step。失敗時は試行/完了block・音数・実時間/CPU時間を実測し、未実行を完了にしない。

## 図と評価

各TargetのFinal E_spec/E_env/E_total/J、全seed値・平均±標本SD(ddof1)、持続/無音、実制御と正解との差（全Targetf0下限/T4ps上限等）を集約。初到達は独立評価の実測点でE_total<=.10の最初step、未到達を空欄と区別し、聴覚的同一性の保証や補間到達時刻としない。

共有plot_style.context、SciencePlots/STIXGeneral/cm/46ptラベル/30pt目盛/29pt凡例/4pt実線、薄い標本SD帯、平滑化/間引き/上部title/gridなし。8Targetの学習曲線と成分/J、Target最上段Final/Selected各seedのspectrogram・共通Target基準RMS包絡、制御値・境界を集約。PSDは従来表示STFT、各Target基準/同一色軸で比較し、Target間にも共通絶対PSD基準の8音図を残す。WAVは各Target共通gain、raw NPZは元振幅。

前期SE MAP元データ未取得のため8点だけのε–ps散布図にFinal平均E_totalを示す。SE/F0等とFinal誤差を探索的散布図で示し、8点から領域全体や因果関係へ一般化しない。次段GCRLの音/組合せ、隠れ層/報酬検証候補は結果を踏まえた提案だけにとどめ、追加学習しない。

既存全成果・物理・未コミットの12/4描画スクリプト/出力/README変更をhash保護する。results/READMEは現在の全文を接頭辞として残して追記する。manifest/PLAN/source snapshotの歴史的原本を改変しない。commit/push/Issue投稿/Notion編集なし。新規保存は本研究目的フォルダだけとし、不要な画像/重複モデルの大量保存はしない。
