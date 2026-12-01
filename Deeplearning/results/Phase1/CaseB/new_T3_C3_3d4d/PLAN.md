# Issue28：正式新T3 C3・一定3D/4Dの事前計画

2026-11-30 JST。GitHub Issue28で正式採用された保存済みC3=[35e6,120e6,2.5e6,49000,49000]だけを共通Targetにする。
診断正本のNPZを読み取り参照し、hashで凍結する。Target音の新規生成・探索・差し替え・個別gainなし。
別Case Bインスタンスの独立oracle1音で音声・状態・native全block統計・実効係数・E_spec/E_env/E/J=0を検査する。
0.20s、dt1e-7、2M native step、50kHz10000samples、初期4状態/遅延/filter0、元16次15kHz lowpassと[199::200]を維持。
元native/model.cpp、model.py、ロードlibrary、式・結合・固定係数、過去wrapper/範囲は変更しない。
独立wrapperで右εだけ20–140Mを受理、右f0=49000を維持。左右source/outputはclampしない。
発声ゲートはIssue27の自身peak末尾20msのAC ratio>.05と直線除去後>.05、finite、silent偽、左右x/y変動proxy。
ゲート・oracleが不一致なら本学習へ進まず報告する。

3D=[ε_l,ps,f0_l]・右ε120M固定、4D=[ε_l,ε_r,ps,f0_l]。共通ε_l25–50M、ps2.5–4M、左f049000–800000。
4D右ε20–140M（幅120M）、両次元右f049000固定。Box(-1,1)の従来線形写像と8D観測を維持する。
ps/左f0の正解は下限。3D固定右εを推定成功に数えない。実メモリをreset/制御更新/全20block終了時に検査。
左右主要ピークと倍音・共通周期を区別する。約870/1730Hzを独立した2基本周波数とはみなさない。

18run=2次元×SAC/TD3/PPO×seed0/1/2、各厳密4096学習step、計73728音。独立評価33点/run=594音。
隠れ層128x128、CPU各1thread、LR3e-4/gamma1/batch32、J=.75E_spec+.25E_env、r=-J、E_total=E_spec+E_env。
SAC/TD3 ReLU、buffer50000/warmup16/trainfreq1/gradient1/tau.005。SACauto_0.01/target_entropy=-dim。
TD3次元別Normal(0,.1)、delay2/targetnoise.2/clip.5。PPO pi/vf別128x128 Tanh、nsteps128/epochs10/clip.2、残り#27実効既定。
SAC actor/critic/entropy各4080、TD3critic4080/actor2040、PPO1280optimizer更新（内部epoch counter320）。
元#27の監査付きagent/更新式を直接再利用し、LR/gradient/parameter/optimizer/Replay/rolloutを監査。
独立評価の前後で学習器/Buffer/RNG/best不変を検査。無音・非持続と数値計算失敗を区別する。
予備検査は全境界・逆写像・固定値・18初期seed、標準対監査付き手法のsynthetic128step×2×6=1536episode（native0）。
native smokeは6組×128step、各2独立評価と4保存再生=804音。追加のTarget感度gridは行わない。
正式runは全検査後に開始。失敗seed差し替え・精度に応じた延長/追加学習なし。中断は会計を保持し復旧条件を記録。
Finalは4096全更新後、Selectedは33点の最初minJ、posthocは最初minE、training_bestは4096行動の最初minJ。
18×4=72詳細独立再生を別会計で監査する。全4役割の音声/状態/指標/制御/モデルを区別して保存。

入口REPORTにC3、Final/Selected各4x6スペクトログラム、全seed/平均SD曲線、制御・波形PSD・必要内部状態を集約する。
plot_style.context、SciencePlots、STIXGeneral/cm、46/30/29pt、4pt実線、標本SD薄帯、無題/gridなし。
従来表示STFT24.576ms/75%overlap/Blackman-Harris、magma、0–10kHz、C3最大PSD共通基準、[-40,0]dBを基本に飽和率で共通軸調整。
報酬STFT不変。平滑化・間引き・頂点省略なし。個別PNG大量作成・重複図なし。旧成果の移動削除0。
共通3変数誤差と右ε誤差を分離。3seed平均±標本SDと対応4D-3D差を報告し一般的優劣/有意性を断定しない。
T1/T2/旧T3/C7、追加Target/seed/手法/5D/時変/実録音は行わない。commit/push/Issue投稿は行わない。
