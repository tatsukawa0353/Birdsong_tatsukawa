# Issue28：正式新T3 C3・一定3D/4D SAC/TD3/PPO

2026-11-30 JST。[Issue #28](https://github.com/tatsukawa0353/Birdsong_tatsukawa/issues/28)の指定どおり、**C3を正式な新T3として採用し、2次元×3手法×3seedの18runを各4096step、計73,728学習音で完了した。** 独立方策評価594音、全4役割の独立詳細再生72音はすべて波形・状態・制御・誤差が完全一致した。追加Target探索・seed追加・T1/T2/旧T3/C7の再学習・commit/pushはない。

## 共通Target：新T3 C3

| ε_l | ε_r | p_s | f0_l | f0_r | 音圧持続proxy | 左右変動proxy | oracle E/J |
|---:|---:|---:|---:|---:|---:|---|---|
| 3.5e7 | 1.2e8 | 2.5e6 | 4.9e4 | 4.9e4 | 0.26648469 | True / True | 0 / 0 |

![target](figures/target.png)


左からTargetのスペクトログラム、無加工音圧（共通Target peak基準）、全表示窓の時間平均PSD。f0_l/rは外力項でHzではない。[Target WAV](audio/C3_Target.wav)。診断の[保存済みC3正本](../target_diagnostics/epsilon_right_20261130/raw/C3.npz)を読み取り参照し、3D/4Dで同じ全NPZ hash・未加工音声を使用する。巨大な正本のコピーは作らない。

別インスタンスoracle1音で音声、全20block状態・native mean/std、source、詳細状態時系列、全native block統計と初期固定係数が完全一致した。C3原本のnative_pressure/filter配列をoracleに重複保存していないデータ形式差を[ゲート](preflight/gate.json)へ明記。一次持続proxyと直線除去後>.05、finite、silent偽、左右x/y変動proxy、右source/output非ゼロを確認した。[事前PLAN](PLAN.md)、[凍結manifest](manifest.json)、[Issue取得時本文](issue_snapshot.json)。

## 同一C3の3D/4D比較

| 次元 | 手法 | Final E_total 平均±SD | Selected E_total 平均±SD | Final持続率 |
|---|---|---|---|---|
| 3 | SAC | 0.105928 ± 0.001923 | 0.100946 ± 0.004834 | 1.0 |
| 3 | TD3 | 0.101733 ± 0.001860 | 0.101165 ± 0.000905 | 1.0 |
| 3 | PPO | 0.080499 ± 0.014756 | 0.077114 ± 0.013230 | 1.0 |
| 4 | SAC | 0.062225 ± 0.004086 | 0.055764 ± 0.001732 | 1.0 |
| 4 | TD3 | 0.157736 ± 0.078615 | 0.151059 ± 0.079253 | 1.0 |
| 4 | PPO | 0.214461 ± 0.007112 | 0.219667 ± 0.013681 | 1.0 |

各3seed、標本SDはddof=1。Finalは4096step全更新後、Selectedは0,128,...,4096の33独立評価点中最初のminJ。Finalの最小E_totalは4D SAC seed1の0.057512だった。数値の最小だけで視覚的な倍音模倣やパラメータ同定の成功とは呼ばず、下の図と内部状態を合わせて評価する。

- SAC：同seedの4D−3DのFinal E_totalは-0.043703 ± 0.002926。この3seedの平均では4Dで低下した。
- TD3：同seedの4D−3DのFinal E_totalは0.056002 ± 0.077223。この3seedの平均では4Dで上昇した。
- PPO：同seedの4D−3DのFinal E_totalは0.133962 ± 0.007646。この3seedの平均では4Dで上昇した。

| 手法 | 役割 | ΔE_total 平均±SD | ΔJ 平均±SD | Δ共通3変数誤差 平均±SD |
|---|---|---|---|---|
| SAC | final | -0.043703 ± 0.002926 | -0.019050 ± 0.014605 | 0.136532 ± 0.096114 |
| SAC | selected | -0.045182 ± 0.006559 | -0.019570 ± 0.012114 | 0.125346 ± 0.098097 |
| TD3 | final | 0.056002 ± 0.077223 | 0.064581 ± 0.061498 | 0.186928 ± 0.184618 |
| TD3 | selected | 0.049894 ± 0.078410 | 0.061788 ± 0.062525 | 0.174641 ± 0.183930 |
| PPO | final | 0.133962 ± 0.007646 | 0.107119 ± 0.006141 | 0.397970 ± 0.014770 |
| PPO | selected | 0.142553 ± 0.013115 | 0.076844 ± 0.009375 | 0.255058 ± 0.021613 |

Δは同じ手法・seedで4D−3Dを計算してから3seedで集約した値。負なら4Dで小さい。3seed・単一予算の結果であり、一般的な優劣や有意性は断定しない。探索次元だけでなく右εの未知性・探索域・ネット出力・SAC entropy目標・ノイズ次元も変わるため、単一因果効果とは呼ばない。

## Final・Selectedの視覚比較

![final_spectrograms](figures/final_spectrograms.png)


![selected_spectrograms](figures/selected_spectrograms.png)


各図4行Target/SAC/TD3/PPO、6列3D seed0/1/2・4D seed0/1/2。Targetを含め全比較パネルで時間・周波数軸・C3 PSD基準と色軸[-40.0, 5.0] dBを共通化した。生成音ごとの正規化はない。明瞭な横線の位置・間隔・倍音の相対強度と時間変動を比較する。SelectedはFinalを置き換えない。

目視では、3Dの3手法と4D SAC全seed・4D TD3 seed0でTargetの強い横線に近い位置の成分が現れたが、弱い成分と相対強度・過渡には差が残る。4D TD3 seed1/2は約1.18kHzの系列と約4.72kHzの最大成分へ移り、4D PPOは約1.83–1.85kHz系列へずれた。Selectedでもこれらの傾向が残る。PPO4DのSelected E_total平均がFinalより大きいのは、Selectedが最小Jで選ばれ、E_totalと目的が異なるためであり、最小E_totalのposthocと区別する。

## 学習曲線・探索・境界

![learning_curves_all_seeds](figures/learning_curves_all_seeds.png)


行seed0/1/2、列3D/4D。各パネル3手法の全33評価点を表示した。

![learning_curves_mean_sd](figures/learning_curves_mean_sd.png)


行E_spec/E_env/E_total/J、列3D/4D。全33点の3seed平均±標本SDを表示。平滑化・間引き・頂点省略をしていない。平均−SDが負になる部分もSD帯を切らず表示する。

今回p_s=2.5e6とf0_l=49000の正解はともに探索下限。SACのtanh、TD3のtanhと学習時Normalノイズ/clip、PPOのGaussianと環境clipでは下限到達性が異なる。行動の境界到達と決定論的方策の復元を区別する。[全探索行動と制御](runs/)は各runのtraining_trace.json.gzに4096行を保存し、[探索統計](exploration.csv)、[境界の割合とFinal方策](boundary_diagnostics.csv)、[Final/Selected/training_best/posthocの差](acquisition_retention.csv)も保存した。E_total≤.10を合否・延長・再試行条件に使用していない。

3D PPOのtraining_best E_totalは0.006979–0.015647だが、Finalは0.063468–0.089481だった。探索で得た良い行動を最終決定論的方策が保持できたわけではない。3D PPOのFinalは全seedでp_s/f0_lが正解の下限に到達した一方、4D PPOはp_s下限・f0_l上限800000に到達した。SACのFinalは両次元で下限そのものに達せず、4Dではf0_lが約65.5–70.9万となった。境界に到達できることだけで復元成功は判断しない。

## 制御値の同定

![final_controls](figures/final_controls.png)


列3D/4D、行ε_l/ε_r/p_s/f0_l。Target、全seed、平均±標本SD。同じ物理量は両次元で同じ軸。**3Dの右ε=1.2e8は固定値で、学習で推定したとは数えない。**

| 次元 | 手法 | 共通3変数の幅正規化誤差 平均±SD | 右ε絶対誤差 平均±SD | 右ε幅正規化誤差 平均±SD |
|---|---|---|---|---|
| 3 | SAC | 0.256188 ± 0.113371 | 固定・推定対象外 | 固定・推定対象外 |
| 3 | TD3 | 0.258894 ± 0.092253 | 固定・推定対象外 | 固定・推定対象外 |
| 3 | PPO | 0.045906 ± 0.014096 | 固定・推定対象外 | 固定・推定対象外 |
| 4 | SAC | 0.392720 ± 0.017309 | 4346621.036530 ± 259381.734865 | 0.036222 ± 0.002162 |
| 4 | TD3 | 0.445822 ± 0.092736 | 29545936.584473 ± 22130473.546322 | 0.246216 ± 0.184421 |
| 4 | PPO | 0.443875 ± 0.019756 | 9109249.114990 ± 2280863.779990 | 0.075910 ± 0.019007 |

共通3変数誤差は|Δε_l|/2.5e7、|Δp_s|/1.5e6、|Δf0_l|/751000の平均。4D右ε誤差は|Δε_r|/1.2e8として別集計し、3Dでは空欄。[全4役割・全seedの誤差と物理値](endpoints.csv)。音響模倣が良くても制御値が一意に決まるとは仮定しない。

SACの共通3変数誤差平均は3Dの0.256188から4Dの0.392720へ増え、音響誤差の低下と逆方向だった。4D SACの右εは約1.155–1.159e8とTargetに近い一方、p_s約2.84–2.87e6と大きな左f0が残る。右εだけの近さを全制御の同定成功とはしない。3D PPOの共通3変数誤差は0.045906で、左εは約3.724–3.922e7、p_s/f0_lは正解下限だった。

## 波形・PSD・左右の状態と倍音

![final_waveform_mean_psd](figures/final_waveform_mean_psd.png)


事前固定の代表seed1。列3D/4D、行5ms RMS、末尾5msの無加工波形、時間平均PSD。Targetと全手法を共通Target peak/PSDで重ねた。位相合わせやドリフト除去・個別gainなし。WAVは全73音に1つの共通gainを使いピーク.95に収め、学習用のTarget peak正規化とは区別する。[全音声索引](AUDIO.md)。聴取による主観評価は実施していない。

![final_labial_states](figures/final_labial_states.png)


末尾20ms。列Target/SAC/TD3/PPO、上2行3Dの変位/速度、下2行4D。青=左、橙=右。代表seed1。変位/速度それぞれに全パネル共通軸を用いる。

| 次元 | 手法 | seed | 左x/y最大PSD [Hz] | 右x/y最大PSD [Hz] | 音声最大PSD [Hz] | SE | ピーク数 |
|---|---|---|---|---|---|---|---|
| 3 | PPO | 0 | 870.0 / 1740.0 | 1740.0 / 1740.0 | 3480.0 | 0.374054 | 7 |
| 3 | PPO | 1 | 870.0 / 1740.0 | 1740.0 / 1740.0 | 3480.0 | 0.374450 | 7 |
| 3 | PPO | 2 | 870.0 / 1740.0 | 1740.0 / 1740.0 | 3480.0 | 0.372442 | 7 |
| 3 | SAC | 0 | 1740.0 / 3480.0 | 1740.0 / 1740.0 | 3480.0 | 0.345375 | 7 |
| 3 | SAC | 1 | 1730.0 / 3470.0 | 1730.0 / 1730.0 | 3470.0 | 0.344264 | 5 |
| 3 | SAC | 2 | 1740.0 / 3470.0 | 1740.0 / 1740.0 | 3470.0 | 0.340451 | 6 |
| 3 | TD3 | 0 | 1740.0 / 3470.0 | 1740.0 / 1740.0 | 3470.0 | 0.357491 | 7 |
| 3 | TD3 | 1 | 1730.0 / 3470.0 | 1730.0 / 1730.0 | 3470.0 | 0.355024 | 7 |
| 3 | TD3 | 2 | 1730.0 / 3470.0 | 1730.0 / 1730.0 | 3470.0 | 0.350985 | 7 |
| 4 | PPO | 0 | 1830.0 / 3660.0 | 1830.0 / 1830.0 | 3660.0 | 0.317122 | 5 |
| 4 | PPO | 1 | 1830.0 / 3660.0 | 1830.0 / 1830.0 | 3660.0 | 0.316923 | 5 |
| 4 | PPO | 2 | 1850.0 / 3700.0 | 1850.0 / 1850.0 | 3700.0 | 0.306842 | 5 |
| 4 | SAC | 0 | 1730.0 / 3460.0 | 1730.0 / 1730.0 | 3460.0 | 0.373089 | 7 |
| 4 | SAC | 1 | 1730.0 / 3470.0 | 1730.0 / 1730.0 | 3470.0 | 0.360821 | 6 |
| 4 | SAC | 2 | 1740.0 / 3470.0 | 1740.0 / 1740.0 | 3470.0 | 0.358777 | 7 |
| 4 | TD3 | 0 | 1730.0 / 3460.0 | 1730.0 / 1730.0 | 3460.0 | 0.369464 | 7 |
| 4 | TD3 | 1 | 1180.0 / 3540.0 | 1180.0 / 1180.0 | 4720.0 | 0.331202 | 7 |
| 4 | TD3 | 2 | 1180.0 / 3550.0 | 1180.0 / 1180.0 | 4730.0 | 0.330448 | 7 |

末尾100msの実時系列のHann periodogram（10Hz bin）から最大PSDと全主要ピークを求めた。表の空欄は持続変動proxy不成立で、数値を実際の持続振動周波数として割り当てていない。最大PSDは基本周波数とは限らない。C3は左変位最大約870Hz、左速度・右変位/速度最大約1730Hz、音声最大約3470Hzで、約870Hzの共通周期の倍音系列である。右1730Hzや音声3470Hzを独立した基本周波数とはみなさない。

[全4役割の周波数/Entropy/ピーク数/Target周期での反復相関](endpoint_frequencies.csv)、[複数主要ピーク](endpoint_frequency_peaks.csv)、[解析定義](frequency_settings.json)を保存した。非持続・複数系列の結果に単一f0を強制していない。εからの線形固有振動数を実測値の代用にしていない。左右の音響/運動の再現と、独立した2つの発振周波数や同期安定性の証明を区別する。

全Final18/18は音圧・左右変動proxyを満たすが、内部状態の模倣は同等ではない。3D PPO全seedは左変位最大870Hz・右1740Hzで、Targetの870/1730Hzに近い主要成分の違いを保った。他のFinalでは左右変位最大が同じ周波数になった。代表seed1の左変位std（native末尾10ms）はTarget0.007733cm、3D PPO0.008201cmに対し4D SAC0.000365cmだった。4D SACは音響の強い横線を近づけながら左振幅が小さい別の内部状態へ達しており、左右変動proxy合格をTargetの振動状態の復元と混同しない。4D PPOのEntropyは約0.307–0.317でTarget約0.372より小さいが周波数系列はずれており、Entropyの小ささだけでは模倣精度を評価できない。

![final_acoustic_terms](figures/final_acoustic_terms.png)


同じ代表seed1の左右outputと共通声道feedback。source_j=α_j(x_j−τ_j y_j)+β_j y_j、output_j=source_j−β_j τ_j dy_j/dt、feedback=−γπ(t−T)。左右の寄与をclampせず、全詳細再生で未フィルタ音圧=output_l+output_r+feedbackを丸め誤差内で確認した。独立音源の因果的寄与率ではない。[左右運動](endpoint_motion.csv)、[source/output](endpoint_sources.csv)、[全native block統計](endpoint_native_blocks.csv)、[詳細時系列NPZ](audit/)。

## 物理・学習条件と実装検証

0.20s一定、native dt1e-7、2Mstep/音、50kHz10000samples。初期4状態/履歴/filter0、16次15kHz Butterworth→[199::200]。左右α1.2e6/β1500、x0=.02cm、D=.01、元の全固定係数・式・遅延・音響結合は不変。元native/model.cpp、model.py、libbirdsong.soと過去wrapper/探索域を変更していない。独立Issue28 wrapperだけ右ε上限1.4e8を受理し、全5制御をreset/入力変更/20block終了時に実メモリで検査した。

3D行動[ε_l,p_s,f0_l]、4D[ε_l,ε_r,p_s,f0_l]、Box(-1,1)から従来線形写像。ε_l25–50M、4D右ε20–140M、p_s2.5–4M、左f049000–800000、右f049000固定。8D定数観測reset[-1,0,...]に正解値は含まれない。r=−J、J=.75E_spec+.25E_env、E_total=E_spec+E_envと報酬STFT・Target peak基準を維持した。

全手法隠れ層128×128、LR3e-4/gamma1/batch32/CPU各1thread。SAC/TD3 ReLU、buffer50000/warmup16/trainfreq1/gradient1/tau.005。SAC auto_0.01/target_entropy=−3/−4。TD3次元別Normal(0,.1)、delay2/targetnoise.2/clip.5。PPO pi/vf別128×128 Tanh、nsteps128/epochs10/clip.2、gae.95/vf.5/ent0/gradclip.5/normalize_advantage=True/target_kl=None。Adam epsはPPO1e-5、他1e-8。その他もIssue27 manifestの実効値とpackage版を維持した。

| 次元 | 手法 | Actor/方策 | Critic/価値 | target Actor | target Critic | policy合計 | optimizer step/run |
|---|---|---|---|---|---|---|---|
| 3 | PPO | 18054 | 17793 | 0 | 0 | 35847 | {'policy_value': 1280} |
| 3 | SAC | 18438 | 36354 | 0 | 36354 | 91146 | {'actor': 4080, 'critic': 4080, 'entropy': 4080} |
| 3 | TD3 | 18051 | 36354 | 18051 | 36354 | 108810 | {'actor': 2040, 'critic': 4080} |
| 4 | PPO | 18184 | 17793 | 0 | 0 | 35977 | {'policy_value': 1280} |
| 4 | SAC | 18696 | 36610 | 0 | 36610 | 91916 | {'actor': 4080, 'critic': 4080, 'entropy': 4080} |
| 4 | TD3 | 18180 | 36610 | 18180 | 36610 | 109580 | {'actor': 2040, 'critic': 4080} |

同じ幅でもparameter数や更新数は同一ではない。全optimizer更新のLR/gradient/parameter/Adam状態と既存の数値停止条件を検査。PPOのraw Gaussianはrolloutへ、clip行動は環境へという標準処理を保持。Replay/rollout・action・物理値・rewardの整合を全73,728行で検査し、594評価の前後で学習器/Buffer/RNG/best不変を確認した。[各run実効設定・全履歴・モデル](runs/)、[ネットワーク初期化](preflight/initialization.json)。

上下限・逆写像・固定値・18初期seedをnative0で確認。標準SB3とIssue27から直接再利用した監査付き手法を、新範囲のsynthetic環境で6組×128step×2=1536episode照合し、重み・optimizer・Buffer・RNGが完全一致した。native smoke6組は各128学習+2独立評価+4保存再生、計804音で一致。旧Issue27のpreflightを再実行・書き換えていない。[事前検査](preflight/tests.json)、[標準手法との一致](preflight/stock_parity.json)、[smoke会計](preflight/smoke_audit.json)。

Final=4096全更新後、Selected=33点の最初minJ、posthoc=33点の最初minE_total、training_best=4096学習行動の最初minJ。training_bestはActorではなく、保存されていない中間ネットワークを復元したとは主張しない。Final/Selected/posthocは推論用重みを保存し、optimizer/Replayからの再開checkpointとは区別する。

## 4役割の音響指標

| 次元 | 手法 | 役割 | E_spec 平均±SD | E_env 平均±SD | E_total 平均±SD | J 平均±SD |
|---|---|---|---|---|---|---|
| 3 | SAC | final | 0.064883 ± 0.023794 | 0.041044 ± 0.025076 | 0.105928 ± 0.001923 | 0.058924 ± 0.011593 |
| 3 | SAC | selected | 0.061424 ± 0.026411 | 0.039521 ± 0.030755 | 0.100946 ± 0.004834 | 0.055949 ± 0.012154 |
| 3 | SAC | training_best | 0.035989 ± 0.005887 | 0.028335 ± 0.019464 | 0.064324 ± 0.013599 | 0.034075 ± 0.000559 |
| 3 | SAC | posthoc | 0.061424 ± 0.026411 | 0.039521 ± 0.030755 | 0.100946 ± 0.004834 | 0.055949 ± 0.012154 |
| 3 | TD3 | final | 0.044029 ± 0.000707 | 0.057704 ± 0.001218 | 0.101733 ± 0.001860 | 0.047448 ± 0.000806 |
| 3 | TD3 | selected | 0.043388 ± 0.000088 | 0.057777 ± 0.000825 | 0.101165 ± 0.000905 | 0.046985 ± 0.000267 |
| 3 | TD3 | training_best | 0.041925 ± 0.006145 | 0.039997 ± 0.030064 | 0.081922 ± 0.023933 | 0.041443 ± 0.002930 |
| 3 | TD3 | posthoc | 0.043732 ± 0.000414 | 0.057281 ± 0.000490 | 0.101013 ± 0.000739 | 0.047119 ± 0.000370 |
| 3 | PPO | final | 0.049102 ± 0.005993 | 0.031397 ± 0.009134 | 0.080499 ± 0.014756 | 0.044676 ± 0.006623 |
| 3 | PPO | selected | 0.045033 ± 0.005482 | 0.032080 ± 0.009776 | 0.077114 ± 0.013230 | 0.041795 ± 0.005670 |
| 3 | PPO | training_best | 0.008660 ± 0.002224 | 0.002843 ± 0.002123 | 0.011503 ± 0.004347 | 0.007206 ± 0.002199 |
| 3 | PPO | posthoc | 0.045990 ± 0.007134 | 0.031119 ± 0.008989 | 0.077109 ± 0.013224 | 0.042272 ± 0.006463 |
| 4 | SAC | final | 0.048636 ± 0.004018 | 0.013589 ± 0.000915 | 0.062225 ± 0.004086 | 0.039874 ± 0.003013 |
| 4 | SAC | selected | 0.044875 ± 0.000899 | 0.010889 ± 0.002622 | 0.055764 ± 0.001732 | 0.036378 ± 0.000080 |
| 4 | SAC | training_best | 0.042650 ± 0.002095 | 0.015588 ± 0.006281 | 0.058238 ± 0.004187 | 0.035885 ± 0.000038 |
| 4 | SAC | posthoc | 0.044875 ± 0.000899 | 0.010889 ± 0.002622 | 0.055764 ± 0.001732 | 0.036378 ± 0.000080 |
| 4 | TD3 | final | 0.145190 ± 0.085055 | 0.012546 ± 0.008085 | 0.157736 ± 0.078615 | 0.112029 ± 0.062157 |
| 4 | TD3 | selected | 0.142018 ± 0.085933 | 0.009042 ± 0.006749 | 0.151059 ± 0.079253 | 0.108774 ± 0.062779 |
| 4 | TD3 | training_best | 0.123768 ± 0.071222 | 0.009741 ± 0.006237 | 0.133509 ± 0.064986 | 0.095261 ± 0.051857 |
| 4 | TD3 | posthoc | 0.142018 ± 0.085933 | 0.009042 ± 0.006749 | 0.151059 ± 0.079253 | 0.108774 ± 0.062779 |
| 4 | PPO | final | 0.196359 ± 0.002595 | 0.018102 ± 0.009611 | 0.214461 ± 0.007112 | 0.151795 ± 0.000679 |
| 4 | PPO | selected | 0.127445 ± 0.022929 | 0.092222 ± 0.012535 | 0.219667 ± 0.013681 | 0.118639 ± 0.014581 |
| 4 | PPO | training_best | 0.046006 ± 0.008259 | 0.017706 ± 0.004974 | 0.063712 ± 0.004212 | 0.038931 ± 0.005081 |
| 4 | PPO | posthoc | 0.196995 ± 0.000154 | 0.003607 ± 0.000295 | 0.200601 ± 0.000388 | 0.148648 ± 0.000162 |

全指標は3seed平均±標本SD。全seedの原数値は[endpoints.csv](endpoints.csv)、全役割の集計は[method_summary.csv](method_summary.csv)に保存した。

## 表示条件・回数・保持

SciencePlots science/ieee/no-latex、STIXGeneral、mathtext=cm、軸/カラーバー46pt、目盛30pt、凡例29pt、線幅4pt実線、共通手法色、標本SD薄帯。grid・上部タイトルなし。寸法を拡張し文字を縮小していない。全9集約図を実artist検査・目視確認した。[表示設定](figures/display_settings.json)。

従来Blackman-Harris24.576ms/75%overlap/constant detrend/density、完全窓のみ、表示10MHz再標本化、0–10kHzを維持。C3 full-band最大表示PSD=1270508018.55を0dBとし、Final/Selected全36生成パネルとTargetで同一基準。採用色軸[-40.0, 5.0]dB、生成パネルの最大は2.452909dB、採用上側飽和率最大0.000000%。0dB超と表示下限未満の率もパネル毎に保存した。これは表示用で、報酬STFTを変更したものではない。

| 計算 | 音数 |
|---|---:|
| 保存済みTarget再利用 | 新規0 |
| 独立oracle | 1 |
| smoke学習/評価/再生 | 768 / 12 / 24 |
| 正式学習 | 73,728 |
| 正式独立方策評価 | 594 |
| 正式4役割詳細再生 | 72 |
| 合計native音 / native step | 75,199 / 150,398,000,000 |

synthetic1536episodeはnative0として別会計。本番並列wallは857.666秒、18worker・各1thread。[実行会計](accounting_complete.json)、[run別時間](training_accounting.csv)、[時間平均±SD](timing_summary.csv)。専有CPUの手法速度benchmarkではない。数値失敗・中断・seed差し替え・追加探索は0。

保存済み音声・状態からの描画を別出力先で検証し、既存Target/モデル/生データ/hash/相対リンクを照合した。[最終監査](audit/final.json)、[再描画監査](redraw_audit.json)、[今回の全hash](hashes.json)、[開始時の旧成果一覧](protected_before.json)。図は本文に用いる集約9枚のみで、不要な個別・seed別・試作・debug画像を残していない。旧成果の移動・削除0。[整理記録](cleanup.json)。入口results/READMEへの追記以外は旧成果のbyte/hashを保持した。

旧T3/T1/T2は[既存54runレポート](../3targets_3d4d/REPORT.md)、C7は[物理診断](../target_diagnostics/epsilon_right_20261130/REPORT.md)への参照のみ。Targetと探索域が異なる旧実験との誤差差を、構造や次元の効果とみなさない。

再現コードはリポジトリのissue28_*.pyと[凍結実行ソース](executed_sources/)に保持する。リポジトリ親から既存環境で実行する。再描画は新しい空の出力先を指定し、物理再計算・学習を行わない。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/birdsong-issue28-mpl \
  Deeplearning/.venv-rl/bin/python -m Deeplearning.issue28_figures --output /tmp/birdsong-issue28-redraw-new
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/birdsong-issue28-mpl \
  Deeplearning/.venv-rl/bin/python -m Deeplearning.issue28_report audit
```

計算順はissue28_prepare stage_a → tests.test_issue28 → issue28_prepare freeze → issue28_training --workers18 → issue28_analysis physics/endpoints → issue28_frequency → issue28_figures → issue28_report report/audit。既存の完成runを上書きせず、物理計算自体の再現は空出力先の別checkoutで同一凍結条件を使う。実行ログは[logs](logs/)に保存した。
