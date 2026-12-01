"""Issue28 report and saved-artifact/protocol/preservation audit."""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import numpy as np
from scipy.io import wavfile
from .issue28_data import ROOT,OUT,TARGET,CORE,METHODS,SEEDS,folder,ready,hashes
from .issue28_analysis import read,load,rows,summaries
from .issue17_artifacts import read_record
from .issue17_extension_data import write_csv
from .issue15_analysis import write_json
from .issue16 import digest


def table(headers,records):
    def cell(x):return str(x).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]+
                     ['| '+' | '.join(cell(x) for x in record)+' |' for record in records])

def number(x):return f'{float(x):.6f}'
def ms(r,key):return number(r[key+'_mean'])+' ± '+number(r[key+'_sample_sd'])
def image(name):return f'![{name}](figures/{name}.png)\n'


def report():
    manifest=ready();runs=summaries();assert len(runs)==18 and all(s['status']=='complete' for s in runs)
    assert read(OUT/'audit/endpoints.json')['passed']
    main=rows('method_summary.csv');paired=rows('paired_summary.csv');endpoints=rows('endpoints.csv')
    frequencies=rows('endpoint_frequencies.csv');settings=read(OUT/'figures/display_settings.json')
    boundaries=[];gaps=[]
    for s in runs:
        trace=read_record(folder('C3',s['dim'],s['method'],s['seed'])/'training_trace.json')
        controls=np.array([r['physical_controls'] for r in trace]);final=s['final'];action=np.asarray(final['actions'][0])
        boundaries.append(dict(dim=s['dim'],method=s['method'],seed=s['seed'],final_action=action.tolist(),
            final_controls=final['physical_controls'],final_boundary_coordinates=int(np.sum(abs(action)==1)),
            training_ps_at_lower_fraction=float(np.mean(controls[:,2]==2.5e6)),
            training_f0_at_lower_fraction=float(np.mean(controls[:,3]==49000)),
            training_right_epsilon_lower_fraction=float(np.mean(controls[:,1]==2e7)) if s['dim']==4 else None,
            training_right_epsilon_upper_fraction=float(np.mean(controls[:,1]==1.4e8)) if s['dim']==4 else None,
            final_policy_statistics=final['policy_statistics']))
        gaps.append(dict(dim=s['dim'],method=s['method'],seed=s['seed'],Final_E=final['acoustic_error'],
            Selected_E=s['selected']['acoustic_error'],training_best_E=s['training_best']['acoustic_error'],
            posthoc_E=s['posthoc']['acoustic_error'],Final_minus_Selected_E=final['acoustic_error']-s['selected']['acoustic_error'],
            Final_minus_training_best_E=final['acoustic_error']-s['training_best']['acoustic_error']))
    write_csv(OUT/'boundary_diagnostics.csv',boundaries);write_csv(OUT/'acquisition_retention.csv',gaps)
    final_table=table(['次元','手法','Final E_total 平均±SD','Selected E_total 平均±SD','Final持続率'],[
        [dim,m,ms(next(r for r in main if (int(r['dim']),r['method'],r['role'])==(dim,m,'final')),'E_total'),
         ms(next(r for r in main if (int(r['dim']),r['method'],r['role'])==(dim,m,'selected')),'E_total'),
         next(r['voiced_mean'] for r in main if (int(r['dim']),r['method'],r['role'])==(dim,m,'final'))]
        for dim in (3,4) for m in METHODS])
    pair_table=table(['手法','役割','ΔE_total 平均±SD','ΔJ 平均±SD','Δ共通3変数誤差 平均±SD'],
        [[r['method'],r['role'],ms(r,'E_total_4D_minus_3D'),ms(r,'J_4D_minus_3D'),ms(r,'common3_error_mean_4D_minus_3D')]
         for r in paired if r['role'] in ('final','selected')])
    all_table=table(['次元','手法','役割','E_spec 平均±SD','E_env 平均±SD','E_total 平均±SD','J 平均±SD'],
        [[r['dim'],r['method'],r['role'],*[ms(r,key) for key in ('E_spec','E_env','E_total','J')]] for r in main])
    parameter_table=table(['次元','手法','共通3変数の幅正規化誤差 平均±SD','右ε絶対誤差 平均±SD','右ε幅正規化誤差 平均±SD'],
        [[r['dim'],r['method'],ms(r,'common3_error_mean'),ms(r,'epsilon_r_abs_error') if r['dim']=='4' else '固定・推定対象外',
          ms(r,'epsilon_r_width_normalized_error') if r['dim']=='4' else '固定・推定対象外'] for r in main if r['role']=='final'])
    geometry=table(['次元','手法','Actor/方策','Critic/価値','target Actor','target Critic','policy合計','optimizer step/run'],
        [[s['dim'],s['method'],s['network_geometry']['actor_parameters'],s['network_geometry'].get('critic_parameters',s['network_geometry'].get('value_parameters')),
          s['network_geometry'].get('actor_target_parameters',0),s['network_geometry'].get('critic_target_parameters',0),s['network_geometry']['total_policy_parameters'],s['optimizer_steps']]
         for s in runs if s['seed']==0])
    frequency_table=table(['次元','手法','seed','左x/y最大PSD [Hz]','右x/y最大PSD [Hz]','音声最大PSD [Hz]','SE','ピーク数'],
        [[r['dim'],r['method'],r['seed'],r['x_l_maximum_PSD_Hz']+' / '+r['y_l_maximum_PSD_Hz'],
          r['x_r_maximum_PSD_Hz']+' / '+r['y_r_maximum_PSD_Hz'],r['audio_maximum_PSD_Hz'],number(r['spectral_entropy']),r['PSD_peak_count']]
         for r in frequencies if r['role']=='final'])
    best=min((r for r in endpoints if r['role']=='final'),key=lambda r:float(r['E_total']))
    conclusions=[]
    for method in METHODS:
        r=next(r for r in paired if r['method']==method and r['role']=='final');delta=float(r['E_total_4D_minus_3D_mean'])
        conclusions.append(f"- {method}：同seedの4D−3DのFinal E_totalは{ms(r,'E_total_4D_minus_3D')}。この3seedの平均では4Dで{'低下' if delta<0 else '上昇'}した。")
    execution=read(OUT/'execution.json');formal=sum(s['training']['episodes'] for s in runs);evaluations=sum(s['independent_policy_evaluations'] for s in runs)
    assert formal==73728 and evaluations==594
    accounted=1+804+formal+evaluations+72
    accounting=dict(target_generation=0,independent_oracle=1,synthetic_episodes=1536,synthetic_native_sounds=0,
        smoke_training=768,smoke_evaluations=12,smoke_replays=24,formal_training=formal,independent_evaluations=evaluations,
        endpoint_detailed_replays=72,total_native_sounds=accounted,total_native_steps=accounted*2000000,
        interrupted_runs=0,recalculated_or_replaced_seeds=0,extra_Target_search=0,research_runs=18)
    write_json(OUT/'accounting_complete.json',accounting)
    saturation=list(settings['saturation'].values())
    text=f'''# Issue28：正式新T3 C3・一定3D/4D SAC/TD3/PPO

2026-11-30 JST。[Issue #28](https://github.com/tatsukawa0353/Birdsong_tatsukawa/issues/28)の指定どおり、**C3を正式な新T3として採用し、2次元×3手法×3seedの18runを各4096step、計73,728学習音で完了した。** 独立方策評価594音、全4役割の独立詳細再生72音はすべて波形・状態・制御・誤差が完全一致した。追加Target探索・seed追加・T1/T2/旧T3/C7の再学習・commit/pushはない。

## 共通Target：新T3 C3

| ε_l | ε_r | p_s | f0_l | f0_r | 音圧持続proxy | 左右変動proxy | oracle E/J |
|---:|---:|---:|---:|---:|---:|---|---|
| 3.5e7 | 1.2e8 | 2.5e6 | 4.9e4 | 4.9e4 | 0.26648469 | True / True | 0 / 0 |

{image('target')}

左からTargetのスペクトログラム、無加工音圧（共通Target peak基準）、全表示窓の時間平均PSD。f0_l/rは外力項でHzではない。[Target WAV](audio/C3_Target.wav)。診断の[保存済みC3正本](../target_diagnostics/epsilon_right_20261130/raw/C3.npz)を読み取り参照し、3D/4Dで同じ全NPZ hash・未加工音声を使用する。巨大な正本のコピーは作らない。

別インスタンスoracle1音で音声、全20block状態・native mean/std、source、詳細状態時系列、全native block統計と初期固定係数が完全一致した。C3原本のnative_pressure/filter配列をoracleに重複保存していないデータ形式差を[ゲート](preflight/gate.json)へ明記。一次持続proxyと直線除去後>.05、finite、silent偽、左右x/y変動proxy、右source/output非ゼロを確認した。[事前PLAN](PLAN.md)、[凍結manifest](manifest.json)、[Issue取得時本文](issue_snapshot.json)。

## 同一C3の3D/4D比較

{final_table}

各3seed、標本SDはddof=1。Finalは4096step全更新後、Selectedは0,128,...,4096の33独立評価点中最初のminJ。Finalの最小E_totalは{best['dim']}D {best['method']} seed{best['seed']}の{number(best['E_total'])}だった。数値の最小だけで視覚的な倍音模倣やパラメータ同定の成功とは呼ばず、下の図と内部状態を合わせて評価する。

{chr(10).join(conclusions)}

{pair_table}

Δは同じ手法・seedで4D−3Dを計算してから3seedで集約した値。負なら4Dで小さい。3seed・単一予算の結果であり、一般的な優劣や有意性は断定しない。探索次元だけでなく右εの未知性・探索域・ネット出力・SAC entropy目標・ノイズ次元も変わるため、単一因果効果とは呼ばない。

## Final・Selectedの視覚比較

{image('final_spectrograms')}

{image('selected_spectrograms')}

各図4行Target/SAC/TD3/PPO、6列3D seed0/1/2・4D seed0/1/2。Targetを含め全比較パネルで時間・周波数軸・C3 PSD基準と色軸{settings['actual_color_limits_db']} dBを共通化した。生成音ごとの正規化はない。明瞭な横線の位置・間隔・倍音の相対強度と時間変動を比較する。SelectedはFinalを置き換えない。

目視では、3Dの3手法と4D SAC全seed・4D TD3 seed0でTargetの強い横線に近い位置の成分が現れたが、弱い成分と相対強度・過渡には差が残る。4D TD3 seed1/2は約1.18kHzの系列と約4.72kHzの最大成分へ移り、4D PPOは約1.83–1.85kHz系列へずれた。Selectedでもこれらの傾向が残る。PPO4DのSelected E_total平均がFinalより大きいのは、Selectedが最小Jで選ばれ、E_totalと目的が異なるためであり、最小E_totalのposthocと区別する。

## 学習曲線・探索・境界

{image('learning_curves_all_seeds')}

行seed0/1/2、列3D/4D。各パネル3手法の全33評価点を表示した。

{image('learning_curves_mean_sd')}

行E_spec/E_env/E_total/J、列3D/4D。全33点の3seed平均±標本SDを表示。平滑化・間引き・頂点省略をしていない。平均−SDが負になる部分もSD帯を切らず表示する。

今回p_s=2.5e6とf0_l=49000の正解はともに探索下限。SACのtanh、TD3のtanhと学習時Normalノイズ/clip、PPOのGaussianと環境clipでは下限到達性が異なる。行動の境界到達と決定論的方策の復元を区別する。[全探索行動と制御](runs/)は各runのtraining_trace.json.gzに4096行を保存し、[探索統計](exploration.csv)、[境界の割合とFinal方策](boundary_diagnostics.csv)、[Final/Selected/training_best/posthocの差](acquisition_retention.csv)も保存した。E_total≤.10を合否・延長・再試行条件に使用していない。

3D PPOのtraining_best E_totalは0.006979–0.015647だが、Finalは0.063468–0.089481だった。探索で得た良い行動を最終決定論的方策が保持できたわけではない。3D PPOのFinalは全seedでp_s/f0_lが正解の下限に到達した一方、4D PPOはp_s下限・f0_l上限800000に到達した。SACのFinalは両次元で下限そのものに達せず、4Dではf0_lが約65.5–70.9万となった。境界に到達できることだけで復元成功は判断しない。

## 制御値の同定

{image('final_controls')}

列3D/4D、行ε_l/ε_r/p_s/f0_l。Target、全seed、平均±標本SD。同じ物理量は両次元で同じ軸。**3Dの右ε=1.2e8は固定値で、学習で推定したとは数えない。**

{parameter_table}

共通3変数誤差は|Δε_l|/2.5e7、|Δp_s|/1.5e6、|Δf0_l|/751000の平均。4D右ε誤差は|Δε_r|/1.2e8として別集計し、3Dでは空欄。[全4役割・全seedの誤差と物理値](endpoints.csv)。音響模倣が良くても制御値が一意に決まるとは仮定しない。

SACの共通3変数誤差平均は3Dの0.256188から4Dの0.392720へ増え、音響誤差の低下と逆方向だった。4D SACの右εは約1.155–1.159e8とTargetに近い一方、p_s約2.84–2.87e6と大きな左f0が残る。右εだけの近さを全制御の同定成功とはしない。3D PPOの共通3変数誤差は0.045906で、左εは約3.724–3.922e7、p_s/f0_lは正解下限だった。

## 波形・PSD・左右の状態と倍音

{image('final_waveform_mean_psd')}

事前固定の代表seed1。列3D/4D、行5ms RMS、末尾5msの無加工波形、時間平均PSD。Targetと全手法を共通Target peak/PSDで重ねた。位相合わせやドリフト除去・個別gainなし。WAVは全73音に1つの共通gainを使いピーク.95に収め、学習用のTarget peak正規化とは区別する。[全音声索引](AUDIO.md)。聴取による主観評価は実施していない。

{image('final_labial_states')}

末尾20ms。列Target/SAC/TD3/PPO、上2行3Dの変位/速度、下2行4D。青=左、橙=右。代表seed1。変位/速度それぞれに全パネル共通軸を用いる。

{frequency_table}

末尾100msの実時系列のHann periodogram（10Hz bin）から最大PSDと全主要ピークを求めた。表の空欄は持続変動proxy不成立で、数値を実際の持続振動周波数として割り当てていない。最大PSDは基本周波数とは限らない。C3は左変位最大約870Hz、左速度・右変位/速度最大約1730Hz、音声最大約3470Hzで、約870Hzの共通周期の倍音系列である。右1730Hzや音声3470Hzを独立した基本周波数とはみなさない。

[全4役割の周波数/Entropy/ピーク数/Target周期での反復相関](endpoint_frequencies.csv)、[複数主要ピーク](endpoint_frequency_peaks.csv)、[解析定義](frequency_settings.json)を保存した。非持続・複数系列の結果に単一f0を強制していない。εからの線形固有振動数を実測値の代用にしていない。左右の音響/運動の再現と、独立した2つの発振周波数や同期安定性の証明を区別する。

全Final18/18は音圧・左右変動proxyを満たすが、内部状態の模倣は同等ではない。3D PPO全seedは左変位最大870Hz・右1740Hzで、Targetの870/1730Hzに近い主要成分の違いを保った。他のFinalでは左右変位最大が同じ周波数になった。代表seed1の左変位std（native末尾10ms）はTarget0.007733cm、3D PPO0.008201cmに対し4D SAC0.000365cmだった。4D SACは音響の強い横線を近づけながら左振幅が小さい別の内部状態へ達しており、左右変動proxy合格をTargetの振動状態の復元と混同しない。4D PPOのEntropyは約0.307–0.317でTarget約0.372より小さいが周波数系列はずれており、Entropyの小ささだけでは模倣精度を評価できない。

{image('final_acoustic_terms')}

同じ代表seed1の左右outputと共通声道feedback。source_j=α_j(x_j−τ_j y_j)+β_j y_j、output_j=source_j−β_j τ_j dy_j/dt、feedback=−γπ(t−T)。左右の寄与をclampせず、全詳細再生で未フィルタ音圧=output_l+output_r+feedbackを丸め誤差内で確認した。独立音源の因果的寄与率ではない。[左右運動](endpoint_motion.csv)、[source/output](endpoint_sources.csv)、[全native block統計](endpoint_native_blocks.csv)、[詳細時系列NPZ](audit/)。

## 物理・学習条件と実装検証

0.20s一定、native dt1e-7、2Mstep/音、50kHz10000samples。初期4状態/履歴/filter0、16次15kHz Butterworth→[199::200]。左右α1.2e6/β1500、x0=.02cm、D=.01、元の全固定係数・式・遅延・音響結合は不変。元native/model.cpp、model.py、libbirdsong.soと過去wrapper/探索域を変更していない。独立Issue28 wrapperだけ右ε上限1.4e8を受理し、全5制御をreset/入力変更/20block終了時に実メモリで検査した。

3D行動[ε_l,p_s,f0_l]、4D[ε_l,ε_r,p_s,f0_l]、Box(-1,1)から従来線形写像。ε_l25–50M、4D右ε20–140M、p_s2.5–4M、左f049000–800000、右f049000固定。8D定数観測reset[-1,0,...]に正解値は含まれない。r=−J、J=.75E_spec+.25E_env、E_total=E_spec+E_envと報酬STFT・Target peak基準を維持した。

全手法隠れ層128×128、LR3e-4/gamma1/batch32/CPU各1thread。SAC/TD3 ReLU、buffer50000/warmup16/trainfreq1/gradient1/tau.005。SAC auto_0.01/target_entropy=−3/−4。TD3次元別Normal(0,.1)、delay2/targetnoise.2/clip.5。PPO pi/vf別128×128 Tanh、nsteps128/epochs10/clip.2、gae.95/vf.5/ent0/gradclip.5/normalize_advantage=True/target_kl=None。Adam epsはPPO1e-5、他1e-8。その他もIssue27 manifestの実効値とpackage版を維持した。

{geometry}

同じ幅でもparameter数や更新数は同一ではない。全optimizer更新のLR/gradient/parameter/Adam状態と既存の数値停止条件を検査。PPOのraw Gaussianはrolloutへ、clip行動は環境へという標準処理を保持。Replay/rollout・action・物理値・rewardの整合を全73,728行で検査し、594評価の前後で学習器/Buffer/RNG/best不変を確認した。[各run実効設定・全履歴・モデル](runs/)、[ネットワーク初期化](preflight/initialization.json)。

上下限・逆写像・固定値・18初期seedをnative0で確認。標準SB3とIssue27から直接再利用した監査付き手法を、新範囲のsynthetic環境で6組×128step×2=1536episode照合し、重み・optimizer・Buffer・RNGが完全一致した。native smoke6組は各128学習+2独立評価+4保存再生、計804音で一致。旧Issue27のpreflightを再実行・書き換えていない。[事前検査](preflight/tests.json)、[標準手法との一致](preflight/stock_parity.json)、[smoke会計](preflight/smoke_audit.json)。

Final=4096全更新後、Selected=33点の最初minJ、posthoc=33点の最初minE_total、training_best=4096学習行動の最初minJ。training_bestはActorではなく、保存されていない中間ネットワークを復元したとは主張しない。Final/Selected/posthocは推論用重みを保存し、optimizer/Replayからの再開checkpointとは区別する。

## 4役割の音響指標

{all_table}

全指標は3seed平均±標本SD。全seedの原数値は[endpoints.csv](endpoints.csv)、全役割の集計は[method_summary.csv](method_summary.csv)に保存した。

## 表示条件・回数・保持

SciencePlots science/ieee/no-latex、STIXGeneral、mathtext=cm、軸/カラーバー46pt、目盛30pt、凡例29pt、線幅4pt実線、共通手法色、標本SD薄帯。grid・上部タイトルなし。寸法を拡張し文字を縮小していない。全9集約図を実artist検査・目視確認した。[表示設定](figures/display_settings.json)。

従来Blackman-Harris24.576ms/75%overlap/constant detrend/density、完全窓のみ、表示10MHz再標本化、0–10kHzを維持。C3 full-band最大表示PSD={settings['reference_psd']:.12g}を0dBとし、Final/Selected全36生成パネルとTargetで同一基準。採用色軸{settings['actual_color_limits_db']}dB、生成パネルの最大は{max(r['maximum_db'] for r in saturation):.6f}dB、採用上側飽和率最大{max(r['above_color_max_fraction'] for r in saturation):.6%}。0dB超と表示下限未満の率もパネル毎に保存した。これは表示用で、報酬STFTを変更したものではない。

| 計算 | 音数 |
|---|---:|
| 保存済みTarget再利用 | 新規0 |
| 独立oracle | 1 |
| smoke学習/評価/再生 | 768 / 12 / 24 |
| 正式学習 | 73,728 |
| 正式独立方策評価 | 594 |
| 正式4役割詳細再生 | 72 |
| 合計native音 / native step | {accounted:,} / {accounted*2000000:,} |

synthetic1536episodeはnative0として別会計。本番並列wallは{execution['wall_s']:.3f}秒、18worker・各1thread。[実行会計](accounting_complete.json)、[run別時間](training_accounting.csv)、[時間平均±SD](timing_summary.csv)。専有CPUの手法速度benchmarkではない。数値失敗・中断・seed差し替え・追加探索は0。

保存済み音声・状態からの描画を別出力先で検証し、既存Target/モデル/生データ/hash/相対リンクを照合した。[最終監査](audit/final.json)、[再描画監査](redraw_audit.json)、[今回の全hash](hashes.json)、[開始時の旧成果一覧](protected_before.json)。図は本文に用いる集約9枚のみで、不要な個別・seed別・試作・debug画像を残していない。旧成果の移動・削除0。[整理記録](cleanup.json)。入口results/READMEへの追記以外は旧成果のbyte/hashを保持した。

旧T3/T1/T2は[既存54runレポート](../3targets_3d4d/REPORT.md)、C7は[物理診断](../target_diagnostics/epsilon_right_20261130/REPORT.md)への参照のみ。Targetと探索域が異なる旧実験との誤差差を、構造や次元の効果とみなさない。

再現コードはリポジトリのissue28_*.pyと[凍結実行ソース](executed_sources/)に保持する。リポジトリ親から既存環境で実行する。再描画は新しい空の出力先を指定し、物理再計算・学習を行わない。

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/birdsong-issue28-mpl \\
  Deeplearning/.venv-rl/bin/python -m Deeplearning.issue28_figures --output /tmp/birdsong-issue28-redraw-new
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/birdsong-issue28-mpl \\
  Deeplearning/.venv-rl/bin/python -m Deeplearning.issue28_report audit
```

計算順はissue28_prepare stage_a → tests.test_issue28 → issue28_prepare freeze → issue28_training --workers18 → issue28_analysis physics/endpoints → issue28_frequency → issue28_figures → issue28_report report/audit。既存の完成runを上書きせず、物理計算自体の再現は空出力先の別checkoutで同一凍結条件を使う。実行ログは[logs](logs/)に保存した。
'''
    (OUT/'REPORT.md').write_text(text)
    (OUT/'README.md').write_text('''# 正式新T3 C3：3D/4D比較

[REPORT](REPORT.md) / [Target](figures/target.png) / [Final](figures/final_spectrograms.png) / [Selected](figures/selected_spectrograms.png) / [音声](AUDIO.md)。

18run・73728学習音、594独立評価、72詳細再生。C3原本を読み取り参照し、過去のTarget・学習結果を保持した。
全指標は[CSV](endpoints.csv)、対応差は[paired_summary](paired_summary.csv)、全履歴・推論用重みは[runs](runs/)、[監査](audit/final.json)と[hash](hashes.json)を参照。
''')
    audio=rows('audio_index.csv')
    (OUT/'AUDIO.md').write_text('# 全役割の音声と生データ\n\n全73音で共通gain、50kHz float32 WAV。学習Target peak正規化とは別。\n\n'+
        table(['名前','WAV','未加工データ'],[[r['name'],f"[WAV]({r['wav']})",f"[NPZ]({r['raw_npz']})"] for r in audio])+'\n')
    print('Integrated report generated for18 runs',flush=True)


def audit():
    manifest=ready();runs=summaries();assert len(runs)==18 and all(s['status']=='complete' for s in runs)
    from .issue24_data import sb3_hashes
    assert sb3_hashes()==manifest['sb3_implementation_sha256']
    assert read(OUT/'preflight/tests.json')['passed'] and read(OUT/'audit/endpoints.json')['passed']
    account=read(OUT/'accounting_complete.json');assert account['formal_training']==73728 and account['independent_evaluations']==594
    assert account['total_native_sounds']==75199 and account['total_native_steps']==150398000000
    all_status=[]
    for scope,budget in ((OUT,4096),(OUT/'preflight/smoke',128)):
        for p in sorted((scope/'runs').glob('*/*/*/*/summary.json')):
            s=read(p);assert s['status']=='complete' and s['source_sha256']==hashes()
            for name,h in s['artifact_sha256'].items():assert digest(p.parent/name)==h,(p,name)
            assert s['training']['episodes']==s['transition_checks']==budget
            assert s['training']['failures']==s['evaluation']['failures']==0
            assert s['training']['native_steps_completed']==budget*2000000
            assert s['independent_policy_evaluations']==1+budget//128
            assert s['optimizer_steps']==s['optimizer_lr_checks']
            assert s['native_checks']>=budget*21
            all_status.append(dict(path=str(p.relative_to(OUT)),budget=budget,passed=True))
    assert len(all_status)==24
    replay_ledger=read(OUT/'audit/ledger.json')
    assert len(replay_ledger)==72 and all(r['status']=='complete' and r['exact'] for r in replay_ledger)
    prefixes=[]
    for dim in (3,4):
        for method in METHODS:
            formal=read_record(folder('C3',dim,method,0)/'training_trace.json')[:128]
            smoke=read_record(folder('C3',dim,method,0,OUT/'preflight/smoke')/'training_trace.json')
            for a,b in zip(formal,smoke):
                for key in ('action','physical_controls','weighted_loss','acoustic_error','stored_action','stored_reward'):
                    assert a[key]==b[key],(dim,method,key)
            assert len(formal)==len(smoke)==128
            prefixes.append(dict(dim=dim,method=method,seed=0,identical_prefix_steps=128))
    log=[json.loads(line) for line in (OUT/'logs/training.log').read_text().splitlines() if line.startswith('{')]
    assert sum(r.get('stage')=='start' for r in log)==18
    assert sum(r.get('stage')=='complete' for r in log)==18
    assert not any(r.get('stage')=='failed' for r in log)
    for item in rows('audio_index.csv'):
        sr,a=wavfile.read(OUT/item['wav']);z=load(OUT/item['raw_npz'])
        assert sr==50000 and a.dtype==np.float32 and a.shape==(10000,)
        np.testing.assert_array_equal(a,(z['audio']*float(item['gain'])).astype(np.float32))
        assert abs(a).max()<=.950001
    settings=read(OUT/'figures/display_settings.json');assert len(settings['figures'])==9
    for record in settings['figures']:assert digest(OUT/'figures'/record['path'])==record['sha256']
    for name,lines in (('learning_curves_all_seeds',18),('learning_curves_mean_sd',24)):
        record=next(r for r in settings['figures'] if r['path']==name+'.png')
        assert len(record['line_vertices'])==lines
        assert all(r['points']==33 for r in record['line_vertices'])
    assert read(OUT/'redraw_audit.json')['passed']
    protected=read(OUT/'protected_before.json');changed=[];cache={}
    for record in protected:
        path=ROOT/record['path'];assert path.is_file(),path
        assert (path.readlink().as_posix() if path.is_symlink() else None)==record['symlink'],path
        real=path.resolve()
        if real not in cache:cache[real]=digest(real)
        if cache[real]==record['sha256']:continue
        assert record['path']=='results/README.md',path
        old=subprocess.check_output(['git','show','HEAD:Deeplearning/'+record['path']],cwd=ROOT)
        import hashlib
        assert hashlib.sha256(old).hexdigest()==record['sha256'] and path.read_bytes().startswith(old)
        changed.append(dict(path=record['path'],before_sha256=record['sha256'],after_sha256=cache[real],reason='Append Issue28 result link; old content retained byte-for-byte'))
    broken=[]
    for md in (OUT/'REPORT.md',OUT/'README.md',OUT/'AUDIO.md'):
        for target in re.findall(r'\]\(([^)]+)\)',md.read_text()):
            if '://' in target or target.startswith('#'):continue
            path=(md.parent/target.split('#')[0]).resolve()
            if path in (OUT/'audit/final.json',OUT/'hashes.json'):continue
            if not path.exists():broken.append(dict(page=str(md),target=target))
    assert not broken,broken
    for name in CORE:assert digest(ROOT/name)==manifest['source_sha256'][name]
    write_json(OUT/'audit/final.json',dict(passed=True,research_runs=18,training_sounds=73728,evaluation_sounds=594,
        endpoint_replays=72,transition_checks=73728,independent_evaluation_invariance_checks=594,native_reruns_for_final_audit=0,
        smoke_and_formal_training_prefix_checks=prefixes,
        run_artifact_hash_checks=all_status,old_files_checked=len(protected),old_files_unchanged=len(protected)-len(changed),
        appended_index_documents=changed,old_Targets_models_numeric_data_and_links_preserved=True,figures_checked=9,
        all33_curve_points_preserved=True,broken_links=broken,requested_seeds_only=True,all_native_failures=0))
    for name in ('issue28_analysis.py','issue28_frequency.py','issue28_figures.py','issue28_report.py'):
        path=OUT/'executed_sources'/name
        if path.exists():assert digest(path)==digest(ROOT/name)
        else:shutil.copyfile(ROOT/name,path)
    records=[dict(path=str(p.relative_to(OUT)),size_bytes=p.stat().st_size,sha256=digest(p))
             for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='hashes.json']
    write_json(OUT/'hashes.json',records)
    print(json.dumps(dict(passed=True,runs=18,training=73728,evaluations=594,replays=72,
        old_files_checked=len(protected),appended_index_documents=len(changed),figures=9)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('report','audit'));args=parser.parse_args()
    report() if args.stage=='report' else audit()
