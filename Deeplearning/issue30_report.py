"""Issue30 report and read-only audit of completed scientific artifacts."""
import argparse
import csv
from pathlib import Path
import re
import shutil
import numpy as np
from .issue30_data import ROOT,OUT,TARGETS,SEEDS,CORE,CONFIG,read,write,sha,ready,folder,target_data
from .issue30_analysis import summaries,protection,accounting

def rows(p):return list(csv.DictReader((OUT/p).open()))
def number(x):return f'{float(x):.6f}' if x not in ('',None) else '未評価'
def ms(r,k):return number(r[k+'_mean'])+' ± '+number(r[k+'_sample_sd']) if int(r['n'])==3 else f'未定義（完了{r["n"]}/3）'
def table(headers,data):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in data])


def report():
    m=ready();execution=read(OUT/'execution.json');stats=rows('role_summary.csv');final=[r for r in stats if r['role']=='final']
    points=rows('endpoints.csv');features=rows('acoustic_features.csv');reach=rows('first_arrival.csv');times=rows('run_accounting.csv')
    target=read(OUT/'targets/diagnostics.json');ledger=read(OUT/'accounting.json');rep=read(OUT/'replay_audit.json')
    valid=sorted([r for r in final if r['E_total_mean']],key=lambda r:float(r['E_total_mean']))
    order=' < '.join(r['target'] for r in valid)
    easy=valid[0]['target'] if valid else '未定';hard=valid[-1]['target'] if valid else '未定'
    main=table(['Target','Final E_total 平均±標本SD','E_spec 平均±SD','E_env 平均±SD','J 平均±SD','持続/3','Final<=.10/3','一度でも<=.10/3'],
        [[r['target'],*[ms(r,k) for k in ('E_total','E_spec','E_env','J')],r['voiced'],
          sum(float(q['E_total'])<=.1 for q in points if q['target']==r['target'] and q['role']=='final'),
          sum(q['reached']=='True' for q in reach if q['target']==r['target'])] for r in final])
    acoustic=table(['ID','ε_l','p_s','f0_l（係数）','SE','F0推定Hz','HNR dB','SCI','状態/未評価理由'],
        [[f"[{r['target']}](audio/{r['target']}_Target.wav)",r['controls'][0],r['controls'][2],r['controls'][3],number(r['features']['SE']),number(r['features']['f0_Hz']),number(r['features']['legacy_HNR_dB']),number(r['features']['SCI']),r['features']['legacy_status']] for r in target['targets']])
    roles=table(['Target','役割','E_total平均±SD','J平均±SD','持続/3'],[[r['target'],r['role'],ms(r,'E_total'),ms(r,'J'),r['voiced']] for r in stats])
    seeds=table(['Target','seed','役割','採用step/試行','E_spec','E_env','E_total','J','ε_l','p_s','f0_l','持続'],
        [[r['target'],r['seed'],f"[{r['role']}](audio/{r['target']}_s{r['seed']}_{r['role']}.wav)" if r['role'] in ('final','selected') else r['role'],r['trial'],*[number(r[k]) for k in ('E_spec','E_env','E_total','J')],*[f'{float(r[k]):.8g}' for k in ('epsilon_l','ps','f0_l')],r['voiced']] for r in points])
    arrival=table(['Target','seed','E_total<=.10','最初の実測評価step'],[[r['target'],r['seed'],r['reached'],r['first_observed_trial'] if r['reached']=='True' else '未到達'] for r in reach])
    timing=table(['Target','seed','状態','学習音','独立評価音','学習wall秒','評価wall秒','総wall秒','CPU秒'],
        [[r['target'],r['seed'],r['status'],r['training_sounds'],r['evaluation_sounds'],*[f'{float(r[k]):.1f}' for k in ('training_wall_s','evaluation_wall_s','elapsed_s','cpu_s')]] for r in times])
    by_target=[]
    for t in TARGETS:
        f=next(r for r in final if r['target']==t);sel=next(r for r in stats if r['target']==t and r['role']=='selected');best=next(r for r in stats if r['target']==t and r['role']=='training_best')
        fr=[r for r in points if r['target']==t and r['role']=='final']
        by_target.append(f"{t}: Final={ms(f,'E_total')}、Selected={ms(sel,'E_total')}、学習候補best={ms(best,'E_total')}。Finalのf0下限解は{sum(r['f0_boundary']=='True' and float(r['f0_l'])==49000 for r in fr)}/3。学習候補の発見・保存方策の選択・最終Actorの保持を区別する。")
    physical=table(['Target','seed','役割','Δε_l','Δp_s','Δf0_l','ε境界','p_s境界','f0境界'],
        [[r['target'],r['seed'],r['role'],*[f'{float(r[k]):.8g}' for k in ('delta_epsilon_l','delta_ps','delta_f0_l')],r['epsilon_boundary'],r['ps_boundary'],r['f0_boundary']] for r in points if r['role'] in ('final','selected')])
    feature_table=table(['Target','seed','役割','SE','ΔSE','F0推定Hz','ΔF0','HNR dB','ΔHNR','SCI','ΔSCI','状態'],
        [[r['target'],r['seed'],r['role'],*[number(r.get(k)) for k in ('SE','delta_SE','f0_Hz','delta_f0_Hz','legacy_HNR_dB','delta_legacy_HNR_dB','SCI','delta_SCI')],r['legacy_status']] for r in features])
    def result(t,role='final'):return next(r for r in stats if r['target']==t and r['role']==role)
    discovery=[]
    for seed in SEEDS:
        trace=read(folder('T1',seed)/'training_trace.json.gz');curve=read(folder('T1',seed)/'curve.json.gz')
        discovery.append([seed,sum(r['sustained_voiced'] for r in trace),len(trace),sum(r['sustained_voiced'] for r in curve),len(curve),number(min(r['acoustic_error'] for r in trace))])
    discovery_table=table(['T1 seed','学習候補の持続数','学習候補数','独立Actorの持続数','評価数','学習候補min E_total（診断）'],discovery)
    observations=f'''T7はFinal {ms(result('T7'),'E_total')}で最も小さく、全3seedがFinalでも暫定閾値を満たした。T3もFinal {ms(result('T3'),'E_total')}で全3seedが閾値以内。ただしT3のseed0/2はε_l約44.0/44.8M、f0_l約211/222kを出力し、正解34M/49kから離れている。小さい音響誤差を正解制御の一意な同定とは解釈できない。

T1はTarget自身の持続proxyが陽性なのに対し、3seed全99回の独立Actor評価が陰性で、Finalの旧周期解析もNo_Peaksだった。以下の保存履歴では持続音候補が4096音中22〜36音に限られ、学習候補のmin E_totalも閾値に届かなかった。f0_l約705〜710kのFinalは正解49kから遠く、この固定条件・予算では探索とActor保持の両方に課題が残る。追加掃引なしに周囲の発声領域の広さや解の不存在は断定しない。SE0は旧PSD gateの戻り値を含み、厳密な無音という意味ではない。

{discovery_table}

T2はFinal {ms(result('T2'),'E_total')}に対して学習中best {ms(result('T2','training_best'),'E_total')}、T5はFinal {ms(result('T5'),'E_total')}に対してSelected {ms(result('T5','selected'),'E_total')}、T8もFinal {ms(result('T8'),'E_total')}に対してSelected {ms(result('T8','selected'),'E_total')}だった。探索で良い候補を見つけることと、4096試行後Actorが保持することは別の問題である。T5のFinal seed変動も大きく、成功例だけを代表にしない。

最高SEのT4はFinal {ms(result('T4'),'E_total')}で、低SEのT2より今回の平均誤差が小さい。SEだけではこの8点の順位を説明できず、T4は持続proxy陽性でも旧HNR gateでF0/SCI未評価となる。持続発声と周期の明確さも別に扱う。

T6はFinal {ms(result('T6'),'E_total')}だが、旧AC周期推定はTarget約778.7Hzに対し全Final約388.8〜391.3Hzとオクターブ違いを示した。E_totalだけで周期構造の一致を判断しない。ACの周期選択や副調波の影響を切り分ける診断は今回実施しておらず、この値だけで真の基本周波数の一意な変化を断定しない。'''
    body=f'''# Issue30 — Case A・前期SE MAP8音の単一音学習

2026-12-16 JST。[Issue30](https://github.com/tatsukawa0353/Birdsong_tatsukawa/issues/30) / [取得本文](issue_snapshot.json) / [凍結PLAN](PLAN.md) / [config](config.json)。

正式24runは**完了{execution['complete_runs']}・失敗{execution['failed_runs']}**、実学習{execution['training_candidates']:,}音、独立評価{execution['independent_evaluations']}音。主結果は4096試行終了後ActorのFinal。暫定閾値<=.10は聴覚的同一性を保証しない。学習中best/SelectedでFinalを置換しなかった。

{main}

Final平均の小さい順は **{order}**。同じ損失/予算での8点の観測順位で、各Targetのpeak/スペクトル構造に依存する誤差尺度を含む。領域全体の固有の学習難度や、全音に最適な条件とは結論づけない。

![8音の学習曲線](figures/learning_acoustic_error.png)

## 今回の8点から分かったこと

{observations}

## Targetを学習前に確認

{acoustic}

全Targetのf0_l=49000で、旧人工Targetの300000と異なる。T6も新規生成した別波形である。IDはcaseA.map8.T1..T8とし、Case Bの同名Targetと区別する。p_sはモデル内の圧力相当量でPaではなく、f0_lは開閉外力係数で音の基本周波数Hzではない。

指定8音を0.20sで生成し、別Case A環境の正解actionで各1回oracleを実行。全てfinite/非無音、末尾持続proxy陽性、全波形がbit一致、E_spec/E_env/E_total/J=0だった。T4のp_s上限と全f0下限を含む往復写像も確認した。F0/SCIの未評価はTargetの差替えや除外に使わない。[Target診断・hash](targets/diagnostics.json)。

![8Target共通絶対PSD](figures/targets_spectrogram_absolute.png)
![8Target共通振幅波形](figures/targets_waveforms.png)

各原音はtargets/T1..T8/target.npz、共通振幅の試聴WAVは各同フォルダのTarget_global_gain.wav。学習結果と比較するTarget WAVはaudio/T1_Target.wav等で、そのTarget自身のpeakを基準とする。[描画設定](display_settings.json)。

## 基準一致と学習条件

Case A、右α=β=0・ε_r35M/f0_r49000、x0=.02cm/D=.01、dt1e-7、状態/全遅延/フィルタ0、50kHz10000sample、0.20s全制御一定。元の支配式・固定係数・libraryを変更していない。1episode1actionの3D絶対値制御、ε_l25–50M、p_s2.5–4M、f0_l49000–800000を全Target共通で探索した。f0を49000へ固定しない。

Issue22のSumOneEnv.step、DomainEnv写像、Constant020Env reset/物理/フィルタ/音響誤差を再利用。変更はTarget入力・保存・評価処理に限った。正解制御の左3変数は既存のparameter-error診断のみで使用し、decodeでAgentの3出力に全て置換する。Agent観測8Dは全Target共通[-1,0,0,0,0,0,0,0]、ネット/optimizer/Replay/envはTarget・seedごと独立、Replayは空から開始し、教師正解やGCRL入力を追加していない。

SAC/MlpPolicy、Actor/Critic128×128 ReLU、LR3e-4、batch32、gamma1、buffer50000、warmup16、train_freq1/gradient_steps1、auto_0.01、target_entropy−3、tau.005/target更新1、CPU各1thread。全実効設定/初期NN重み/形状がIssue22のlambda=.75・同seedと一致。変更後の環境で旧Targetの最初128学習試行と0/128Actorを再現し、既存の行動/報酬/全学習器/optimizer/Replay/RNGに完全一致した。[基準prefix照合](preflight/baseline_prefix.json)。

報酬r=−J、J=.75E_spec+.25E_env、共通E_total=E_spec+E_env。各Target自身のpeakによる従来の損失正規化、係数和1・2倍補正なし。SE/HNR/SCIは報酬へ追加していない。後続のLR変更・局所探索・逐次増減・深さ/幅比較・転移は混用していない。各optimizerは4080更新/run。

## Finalと診断の区別

Selectedは0,128,...4096の33独立Actor評価の最初minJ、posthocは最初minE_total、training_bestは4096実学習候補の最初minJ。Finalは全更新後のActorを新規環境で1action再生した値であり、探索中の最良音とは別である。失敗seedを完了seedだけの平均へ置換しない。

{roles}

{chr(10).join(by_target)}

{seeds}

### 暫定閾値への到達

{arrival}

初到達は33実測評価の最初のE_total<=.10のみで、未到達とstep0到達を区別する。checkpoint間の補間時刻や学習bestの到達をActor到達へ置換しない。[全履歴CSV](learning_curves.csv) / [各seed図](figures/learning_all_seeds.png) / [E_spec](figures/learning_log_spectral.png) / [E_env](figures/learning_envelope.png) / [J](figures/learning_weighted_loss.png)。

## 音響・制御の再現

![Final T1–T4](figures/spectrogram_final_group1.png)
![Final T5–T8](figures/spectrogram_final_group2.png)
![Selected T1–T4](figures/spectrogram_selected_group1.png)
![Selected T5–T8](figures/spectrogram_selected_group2.png)
![RMS包絡](figures/RMS_envelopes.png)

各Target最上段、seed0/1/2を同一時間・周波数・PSD基準・カラースケールで比較。Blackman–Harris nperseg245760/noverlap184320、10MHz表示再標本化、0–10kHz、完全窓のみ。色軸−70〜10dB、Targetごとの全帯域最大PSDをFinal/Selectedで共用。音ごとの独立正規化や位相合わせはしない。RMS窓5ms、Target自身のpeakをTarget/全生成音で共用する。raw NPZは元振幅、WAVは同じTarget由来gainのfloat32。[音声索引](audio_index.csv)。

{physical}

![正解からの制御値差](figures/parameter_errors.png)

全正解f0は下限、T4のp_sは上限である。音が近くても3制御が一致するとは限らず、境界への到達も正解制御の同定と同一視しない。誤差は物理値の差を診断したもので報酬には加えない。[全指標/制御CSV](endpoints.csv)。

## 前期との接続・未解決の来歴

前期f0=49000の元MAP CSV/音声と12/4資料スライド62の原本PDFは、このcheckoutでは未取得。利用できたf0=1e7のCSVは別条件なので転用しなかった。旧コード候補には0.12s/native10MHz、ソース内x0=.04とフォルダ名.02の不一致等があり、前期の実行時版と物理条件の完全な来歴を確定できない。元MAPを変更せず、当時の音響構造との直接一致検査は未実施と明記する。指定点はIssue/12月7日Notionロードマップと一致した。[ロードマップ取得記録](roadmap_snapshot.json)。

旧SEコードの0s開始・Blackman–Harris/245760/184320・250–12000Hz・帯域PSD gate1e5・Shannon base2/log2(bin数)を使用。HNR/SCIは旧Birdsong_HNR_index.pyの関数/定数だけをAST抽出し、旧スクリプトのmainやファイル出力は実行していない。現在の0.20s/50kHzフィルタ済み音を10MHzへ再標本化し、Target/Final/Selectedに同一ROI/窓/周波数/正規化を適用した。再標本化は失われた情報を増やさず、旧raw0.12sの指標値と数値的に同一とは保証しない。[定義・ソースhash](legacy_provenance.json)。

F0は旧AC250–3500Hzの代表周期推定、HNRは10ms/5ms hop、SCIは250–12000HzのWelch重心/f_AFFで、旧HNR>=3.8dB等の判定を維持する。未評価理由を残し、基本周期が不確かな音を無理に埋めない。SEはスペクトルの平坦さの記述量で、複雑性・発声を単独で判定しない。旧gateによりSE0が返る場合もある。公式SAPの認証指標としては扱わない。

{feature_table}

![MAP指定8点とFinal誤差](figures/MAP_8points_error.png)
![音響特徴量とFinal誤差](figures/features_vs_error.png)

背景は8点の散布図だけで、元MAPや全域の値を生成・補間していない。8点・3seed・単一損失/予算による探索的な関連であり、SE/F0が学習難度を因果的に決めるとはしない。F0未評価点はF0図から除き、理由は[音響特徴量CSV](acoustic_features.csv)と[未評価監査](feature_audit.json)に残した。

## 次の比較候補（未実施）

現基準では平均誤差の小さい{easy}と大きい{hard}を、まずGCRLの少数組合せ候補として対比できる。加えて、低SEのT2/T7、高SEでF0/SCI不確実性のあるT4、構造の異なるT5等を含む組合せを検討し、単一音でのseed変動も基準にする。これは結果後の研究提案であり、今回共通Agent・目標表現・転移・追加学習を実装したことにはならない。Target正解制御をGCRL入力に渡さない。

難しい音・seed変動の大きい音について、128×128×128/4層等の深さを一要因として比較し、その後に報酬の誤差定義/重み・予算を別々に検証する候補がある。全8音に最適という前提や、報酬/層/探索範囲を同時に変える結論は採らない。f0上限800000も全発声域の保証ではなく、現比較の固定条件である。

## 実行会計・監査

{timing}

本計算全体wall={execution['wall_s']:.1f}秒、24worker各CPU1thread。学習時間は学習中の評価/保存を差し引いた#22と同じ測定。学習{execution['training_candidates']}音、独立評価{execution['independent_evaluations']}音、保存4役割の独立再生{rep['sounds']}音。事前計算は{ledger['preflight_native_sounds']}音で分離し、総{ledger['total_native_sounds']}音/正常換算{ledger['nominal_native_steps']:,} native step。[実行会計](accounting.json) / [run別](run_accounting.csv)。

事前smokeで設定tuple/listの表現差、およびSB3 autoreset前の波形保存位置を修正した。正式24run開始前の保存/照合処理の修正で、旧失敗記録・実計算音数を保持する。前者は学習0/音0、後者は8学習音+8評価音、基準prefixの再確認130音も追加事前会計に含めた。数値条件・Target・SAC更新は変えず、正式runの失敗差替えや再調整はしていない。[表現修正](preflight/representation_fix.json) / [保存修正](preflight/wave_capture_fix.json)。

全学習transitionの写像/報酬、792独立評価での学習器/Replay/RNG不変、保存モデル/Final/Selected/posthoc/学習bestの波形・制御・誤差を検査した。[学習監査](training_audit.json) / [独立再生](replay_audit.json) / [既存保護](protection_audit.json) / [最終監査](audit.json)。既存の未コミット12/4描画コード・成果とREADME接頭辞を保護した。commit/push/Issue/Notionへの投稿は未実施。

全図は共通plot_style.context/SciencePlots/STIXGeneral/cm、46ptラベル/30pt目盛/29pt凡例/4pt実線、薄い標本SD、グリッド/上部title/平滑化/間引きなし。不要なseed別単独図を大量生成しない。凍結学習source/manifest/PLAN、全ログ、必要なモデル・raw/WAV・CSV・集約図と監査を本目的フォルダに保存した。[再現・読み取り監査](REPRODUCE.md)。
'''
    (OUT/'REPORT.md').write_text(body)
    (OUT/'README.md').write_text('# Case A MAP8 Target単一音学習\n\n[REPORT](REPORT.md) / [PLAN](PLAN.md) / [config](config.json) / [manifest](manifest.json) / [再現](REPRODUCE.md)。\n\nID caseA.map8.T1..T8、各SAC128/lambda=.75/3seed/4096。GCRL/転移/逐次制御は未実施。\n')
    (OUT/'REPRODUCE.md').write_text('''# 再現・オフライン監査

親ディレクトリから `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/birdsong-mpl Deeplearning/.venv-rl/bin/python -m Deeplearning.issue30_report audit` を実行する。保存物だけを読み、新規音・学習・元成果の変更は行わない。

実行順はprepare setup/stage_a→tests mapping/baseline/smoke/replay→prepare freeze→training→analysis tables/replays/features→figures all→report finalize。事前修正の旧smoke/ソース/ログも保存。完了/失敗runは重複実行せず、未完了を上書きしない。独立replaysは96native音を生成するので、保存結果の確認には読み取りauditを使う。

新規の再現計算は別checkout/別実験IDで行う。既存manifest/PLAN/source snapshotを書き換えない。推論checkpointはpolicy/target-Critic/entropyで、完全なoptimizer/Replay再開形式ではない。Target/seed間で共有学習はせず、GCRL入力を追加していない。各0.20sのnative状態・遅延・フィルタはゼロから。

旧MAP/raw音声は未取得で8点散布図のみ。旧音響スクリプトはASTで関数/定数だけを抽出し、main処理は呼ばない。HNR/SCIの不明値はstatusとともに空欄。解析ソースと旧定義のhashはlegacy_provenance/analysis_sourcesを参照する。
''')


def audit(save=False):
    from scipy.io import wavfile
    from .acoustics import distance
    from .issue22_data import target_data as original_target_data
    ready();protected=protection(save=save)
    old_wave,old_controls=original_target_data();new_wave,new_controls=target_data('T6')
    assert old_controls[3]==300000 and new_controls[3]==49000
    assert not np.array_equal(old_wave,new_wave),'T6 must not reuse the former300k Target'
    legacy=read(OUT/'legacy_provenance.json')
    for key in ('SE','HNR_SCI'):
        assert sha(ROOT.parent/legacy[key+'_source'])==legacy[key+'_source_sha256'],key
    if (OUT/'analysis_checksums.json').exists():
        for name,h in read(OUT/'analysis_checksums.json').items():
            assert sha(ROOT/name)==h and sha(OUT/'analysis_sources'/name)==h,name
    assert read(OUT/'training_audit.json')['passed'] and read(OUT/'replay_audit.json')['passed']
    model_count=0;raw_count=0
    for s in summaries():
        p=folder(s['target'],s['seed'])
        for name,h in s['artifact_sha256'].items():assert sha(p/name)==h,name
        model_count+=len(list(p.glob('*.pt')))
        target,_=target_data(s['target']);scale=float(abs(target).max())
        for role in ('final','selected','posthoc','training_best'):
            with np.load(p/f'{role}.npz') as z:comp=distance(target,z['audio'],50000,scale=scale)
            assert comp['log_spectral']==s[role]['acoustic_components']['log_spectral'] and comp['envelope']==s[role]['acoustic_components']['envelope'];raw_count+=1
    waves=rows('audio_index.csv')
    for r in waves:
        peak=float(abs(target_data(r['target'])[0]).max());assert float(r['gain'])==1/peak
        with np.load(OUT/r['npz']) as z:expected=(z['audio']/peak).astype(np.float32)
        rate,w=wavfile.read(OUT/r['wav']);assert rate==50000;np.testing.assert_array_equal(expected,w)
    display=read(OUT/'display_settings.json')
    global_peak=max(float(abs(target_data(t)[0]).max()) for t in TARGETS)
    assert display['target_global_wav_gain']==1/global_peak
    for t in TARGETS:
        target,_=target_data(t)
        for p,peak in [(OUT/f'targets/{t}/Target_global_gain.wav',global_peak),
                       (OUT/f'audio/{t}_Target.wav',float(abs(target).max()))]:
            rate,w=wavfile.read(p);assert rate==50000
            np.testing.assert_array_equal((target/peak).astype(np.float32),w)
    metadata=read(OUT/'figures_targets.json')+read(OUT/'figures_all.json')
    for r in metadata:assert sha(OUT/r['path'])==r['sha256'],r['path']
    bad=[]
    for p in OUT.glob('*.md'):
        for u in re.findall(r'\]\(([^)\n]+)\)',p.read_text()):
            if u.startswith(('http:','https:','#')):continue
            destination=p.parent/u.split('#')[0]
            # During the first saving audit, its own file is emitted below.
            # Every later read-only audit requires that file to exist.
            if not destination.exists() and not (save and destination==OUT/'audit.json'):bad.append([p.name,u])
    assert not bad,bad
    if (OUT/'artifact_checksums.json').exists():
        for p,h in read(OUT/'artifact_checksums.json').items():assert sha(OUT/p)==h,p
    result=dict(passed=True,models=model_count,raw_acoustic_checks=raw_count,WAV_checks=len(waves)+2*len(TARGETS),figures=len(metadata),
                original_files_protected=protected['files_checked'],uncommitted_prefix_preserved=True,T6_audio_differs_from_former_Target=True,
                new_native_sounds=0,broken_links=bad)
    if save:write(OUT/'audit.json',result)
    print(result,flush=True);return result


def finalize():
    protection();accounting();report();audit(save=True)
    names=('issue30_analysis.py','issue30_features.py','issue30_figures.py','issue30_report.py','plot_style.py')
    for n in names:
        p=OUT/'analysis_sources'/n;p.parent.mkdir(exist_ok=True);shutil.copyfile(ROOT/n,p)
    write(OUT/'analysis_checksums.json',{n:sha(ROOT/n) for n in names})
    excluded={'artifact_checksums.json','audit.json','storage_after.json','finalize.log'}
    write(OUT/'checksum_policy.json',dict(excluded=sorted(excluded),reason='self/mutable audit/storage and live finalization stdout'))
    write(OUT/'artifact_checksums.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in excluded})
    write(OUT/'storage_after.json',dict(files=sum(p.is_file() for p in OUT.rglob('*')),bytes=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())))
    audit()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('report','audit','finalize'));globals()[p.parse_args().stage]()
