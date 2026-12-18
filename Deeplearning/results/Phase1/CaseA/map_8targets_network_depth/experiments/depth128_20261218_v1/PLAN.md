# MAP8音・SAC隠れ層数比較：事前固定計画

2026-12-18 JST。experiment_id=depth128_20261218_v1。Issue #31。
Case Aの既存T1..T8と2層24runは読取専用。Targetの生成・再学習0。
幅128を固定しActor/twin Critic/target Criticを共通の2/3/4隠れ層にする。
新規は3層24run、4層24run、全48runを独立初期化する。各4096行動、
196608学習音、0,128,...,4096の33決定論的独立評価/run、計1584評価音。
同seedが初期候補列・学習軌跡の一致を保証するとは扱わない。

Case A、右alpha=beta=0、epsilon_r=35M、f0_r=49000、x0=.02cm、D=.01。
一定3D絶対値制御、1episode=1action。epsilon_l25..50M、ps2.5..4M、
f0_l49000..800000を全Target共通に探索し、正解f0を固定/教師投入しない。
dt1e-7、状態/遅延/フィルタreset、.20s/50kHz、STFT/損失正規化を継承。
SAC/MlpPolicy/ReLU、lr3e-4、batch32、gamma1、buffer50000、warmup16、
train_freq1、gradient_steps1、auto_0.01、target_entropy=-3、tau.005、
target_update_interval1、CPU各1thread。各optimizer4080更新/run。
reward=-J、J=.75 E_spec+.25 E_env、共通E_total=E_spec+E_env。
環境/報酬/更新順は#30を再利用し、変更する学習条件はnet_archのみ。
実パラメータ数も記録し、深さ単独の因果効果と断定しない。

実験前に全Target/hash/設定と24既存run・48モデルの実層を監査する。
2層の新factory初期重み/実効設定は既存初期値と完全一致させる。
native smokeはT6・seed0・3/4層各64行動+0/64の2評価+4役割再生、
計128学習+4評価+8再生=140音。研究runに混入させない。
環境写像/全8Target/観測/新構造/報酬設定は非積分テストも実施する。
事前検証に失敗した場合は失敗と実際の音数を別記録し、正式学習前に修正。
正式runは完了/失敗とも不変、重複実行なし。未完了出力も上書きしない。

Finalは4096最終更新後Actor。Selectedは33評価の最初minJ。
posthoc最初minE_total、training_best最初minJは診断で、Finalへ置換しない。
全48runのFinal/Selected/posthoc推論モデルと4役割のraw波形/制御を保存し、
独立環境で192音を再生、波形・action・物理制御・誤差の完全一致を検証する。
学習履歴196608件の報酬・写像・Replay検査と全独立評価の学習器不変を監査。
失敗/非持続seedを含めた全3seed値・平均・標本SD(ddof1)を集計する。

8Target別の曲線・Final/Selected誤差/制御/持続proxy・対応する基準seedとの差、
全8音の平均・最悪Target・持続率・暫定E_total<=.10の数/初到達実測stepを示す。
閾値は聴覚的同一性の保証ではない。Target別の正規化の差に留意する。
音ごとに構造を事後選択せず、共通構造を平均/難音/seed安定性から検討する。
追加手法/報酬/LR/予算/域変更/Case B/実歌/転移/GCRL学習は実施しない。

各depth×Target×Final/SelectedにTarget/seed0/seed1/seed2の2×2 PNG、計48枚。
4小図全てTime [s]/Frequency [kHz]、数値目盛、0..0.20s/0..10kHz。
全構造/seed/役割で同Targetの最大全帯域PSDとmagma/-70..10dBを共有。
共通カラーバーは相対PSDでdB SPLではない。個別peak正規化なし。
plot_style.context、STIXGeneral/cm、46/30/29pt、線幅4実線、薄い標本SD帯。
文字切れ/重なり/軸/色範囲/誤差を機械検査し、代表図を目視する。
旧F0/SE/HNR/SCIを同一定義で比較しNAの理由とSE0 gateフラグを併記する。
保存音の波形/PSD/ACを追加物理計算なしで確認し、倍音/副調波・周期倍化と
推定器の不確実性を区別する。音響誤差と正解制御の同定は別評価。

旧成果をhashとsymlink対応で保護。原本manifest/hash/snapshot/PLANを改変しない。
新しい全成果は本実験ID内、入口はresults/README.md。旧索引は接頭辞を保持する。
移動/削除0、不要な試作図なし、commit/push/Issue投稿なし。
正常時の追加native音は196608+1584+192+140=198524、Target生成0、基準学習0。
実時間/CPU時間/native attempted/completed stepsは実測で会計する。
