"""Evidence-based report and saved-artifact audit; no learning or synthesis."""
import argparse
import csv
import os
from pathlib import Path
import re
import shutil
import numpy as np
from .issue29_data import ROOT,OUT,IDS,SEEDS,TARGET,CONFIG,read,write,sha,ready,folder
from .issue29_analysis import summaries,protection,accounting


def rows(name):
    return list(csv.DictReader((OUT/name).open()))


def md(headers,data):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+
                     ['| '+' | '.join(str(v).replace('|','/') for v in r)+' |' for r in data])


def num(x):
    return f'{float(x):.6f}' if x not in ('',None) else '未定義'


def mean_sd(r,k):
    return num(r[k+'_mean'])+' ± '+num(r[k+'_sample_sd']) if int(r['n'])==3 else f'未定義（完了{r["n"]}/3）'


def report():
    ready();ss=summaries();execution=read(OUT/'execution.json');stats=rows('condition_summary.csv')
    points=rows('endpoints.csv');extra=rows('supplemental_initials.csv');ac=rows('run_accounting.csv')
    training=read(OUT/'training_audit.json');ledger=read(OUT/'accounting.json');replay=read(OUT/'replay_audit.json')
    final=[r for r in stats if r['role']=='final']
    ranking=sorted([r for r in final if r['E_total_mean']],key=lambda r:float(r['E_total_mean']))
    lead=('Final E_totalの観測平均が最小だった条件は'+ranking[0]['condition']+'（'+mean_sd(ranking[0],'E_total')+'）。' if ranking else '完了3seedの条件がなく、Final平均は未定義。')
    if len(ranking)==4:
        old={'A1':.14745,'B1':.14745,'A2':.44885,'B2':.44885}
        if all(float(r['E_total_mean'])>old[r['condition']] for r in final):
            lead+='4条件とも対応する旧絶対値SACのFinal参照平均を下回らず、この予算では平均終端精度の改善を確認できなかった。評価方法は異なるため、下記の交絡を含む観測として扱う。'
    main=md(['条件','Final E_total 平均±標本SD','Final J 平均±標本SD','Final持続/3'],
            [[r['condition'],mean_sd(r,'E_total'),mean_sd(r,'J'),r['voiced']] for r in final])
    allmetrics=md(['条件','役割','E_spec 平均±SD','E_env 平均±SD','E_total 平均±SD','J 平均±SD','持続/3'],
                  [[r['condition'],r['role'],*[mean_sd(r,k) for k in ('E_spec','E_env','E_total','J')],r['voiced']] for r in stats])
    perseed=md(['条件','seed','役割','checkpoint/試行','E_spec','E_env','E_total','J','ε_l','p_s','f0_l','持続'],
               [[r['condition'],r['seed'],r['role'],r['checkpoint'],*[num(r[k]) for k in ('E_spec','E_env','E_total','J')],
                 *[f'{float(r[k]):.8g}' for k in ('epsilon_l','ps','f0_l')],r['voiced']] for r in points])
    initials=md(['条件','seed','初期値','初期f0','終端E_total','終端J','最良途中J','最良step','終端持続'],
                [[r['condition'],r['seed'],r['initial_kind'],r['initial_f0_l'],num(r['E_total']),num(r['J']),num(r['best_J']),r['best_step'],r['voiced']] for r in extra])
    timing=md(['条件','seed','状態','学習行動','初期音','中点評価音','補足評価音','learn wall秒※','全評価wall秒※','総wall秒','CPU秒'],
              [[r['condition'],r['seed'],r['status'],r['training_actions'],r['training_initial_sounds'],r['midpoint_evaluation_sounds'],r['supplemental_sounds'],
                *[f'{float(r[k]):.1f}' if r[k] else '' for k in ('learning_wall_including_midpoint_eval_s','all_evaluation_wall_s','elapsed_s','process_cpu_s')]] for r in ac])
    episode_rows=rows('training_episodes.csv');move=[]
    for c in IDS:
        er=[r for r in episode_rows if r['condition']==c];vr=[r for r in training['runs'] if r['condition']==c]
        high_start=[r for r in er if float(r['initial_f0'])>800000]
        move.append([c,len(er),len(high_start),sum(r['entered_restricted']=='True' for r in high_start),
                     sum(r['ever_voiced']=='True' for r in er),sum(r['terminal_voiced']=='True' for r in er),
                     sum(r['training_voiced'] for r in vr),sum(r['training_silent'] for r in vr)])
    movement=md(['条件','学習episode','初期f0>800k','そのうち≤800kへ到達','途中持続ありepisode','終端持続episode','持続学習音','無音学習音'],move)
    # Describe the measured effect without selecting a new condition or seed.
    reward_comparison=[]
    for a,b in [('A1','B1'),('A2','B2')]:
        ra=next(r for r in final if r['condition']==a);rb=next(r for r in final if r['condition']==b)
        if ra['E_total_mean'] and rb['E_total_mean']:
            diff=float(rb['E_total_mean'])-float(ra['E_total_mean'])
            reward_comparison.append(f'{b}−{a}のFinal平均E_total差は{diff:+.6f}。改善量報酬で観測平均が'+('低下' if diff<0 else '上昇')+'したが、3seed/単一Targetの予備結果である。')
            paired=[]
            for seed in SEEDS:
                av=next(r for r in points if r['condition']==a and int(r['seed'])==seed and r['role']=='final')
                bv=next(r for r in points if r['condition']==b and int(r['seed'])==seed and r['role']=='final')
                paired.append(float(bv['E_total'])-float(av['E_total']))
            reward_comparison.append('seed0/1/2の同範囲での差は'+', '.join(f'{x:+.6f}' for x in paired)+f'。改善したseedは{sum(x<0 for x in paired)}/3で、平均差だけから全seedに一貫した改善とはしない。')
    discovery=[]
    for c in IDS:
        records={r['role']:r for r in stats if r['condition']==c}
        if all(records[k]['E_total_mean'] for k in ('final','training_best','final_rollout_best')):
            f,b,m=[float(records[k]['E_total_mean']) for k in ('final','training_best','final_rollout_best')]
            discovery.append(f"{c}では学習bestの平均E_total={b:.6f}、最終Actorの途中best={m:.6f}に対し、終端Final={f:.6f}。学習bestから終端への差は{f-b:+.6f}、同一Actorの途中bestから終端への差は{f-m:+.6f}であり、候補発見と方策の終端保持を分けて読む。")
    initial_dependence=[]
    for c in ('A2','B2'):
        group={k:[float(r['E_total']) for r in extra if r['condition']==c and r['initial_kind']==k] for k in ('low','mid','high','common')}
        if all(len(v)==3 for v in group.values()):
            initial_dependence.append(c+'の最終Actorは低/中/高/common初期値の順に平均E_total='+', '.join(f'{np.mean(group[k]):.6f}' for k in group)+'。同じ最終方策でも初期条件により終端が異なり得るため、中点の主結果だけを全初期値の性能とみなさない。')
    endpoint_source='../domain_diagnostics/diagnostics/target.npz'
    body=f'''# Issue29 — Case A・3D逐次増減量制御

2026-12-01 JST。[Issue29](https://github.com/tatsukawa0353/Birdsong_tatsukawa/issues/29) / [計算前PLAN](PLAN.md) / [取得本文](issue_snapshot.json)。

正式12runは完了{execution['complete_runs']}・失敗{execution['failed_runs']}。{lead}
主結果は**4096学習行動終了後Actorを各範囲の中点から64step進めた終端**であり、途中の最良音への差替えではない。代表例は事前固定seed1・中点。

{main}

![学習曲線・中点rollout終端](figures/learning_E_total.png)

![事前固定seed1・中点のepisode軌跡](figures/episode_representative_seed1_mid.png)

[Target WAV](audio/Target.wav) / [保存Target原音]({endpoint_source}) / [Target来歴](target_provenance.json) / [全生成音索引](audio_index.csv)。

![Target最上段・Final・全seed](figures/final_spectrograms_all_seeds.png)

## 条件と実装

| ID | f0_l範囲 | 報酬 |
|---|---|---|
| A1 | 49000–800000 | −J_next |
| A2 | 49000–10000000 | −J_next |
| B1 | 49000–800000 | J_current−J_next |
| B2 | 49000–10000000 | J_current−J_next |

θ=(ε_l,p_s,f0_l)、Δθ=[625000,37500,250000]×a、θ_next=clip(θ+Δθ)。ε_l=25–50M、p_s=2.5–4M、a∈[-1,1]^3。Replayは実際の増減コマンドであり、絶対制御値ではない。実増減・clip有無・適用値・前後観測も全行に保存した。隣接step間の制限であり、旧#26のminJ中心の局所探索とは異なる。

観測6Dは現在3制御の条件内正規化値、現在E_spec/E_env、t/64。誤差を再定義/再スケールせず、ネット入力はfloat32とした。正解制御値は学習・初期化・報酬計算・行動補正に使用せず、波形Targetだけを報酬へ渡した。初期制御は事前保存した独立PCG64(290026+seed)の連続一様64×3列を各範囲に写像し、A1/B1およびA2/B2の全初期値を一致させた。

1episode=64行動、早期の良好音で終了しない。物理の状態/遅延履歴/フィルタは**各0.20秒音のたびにゼロリセット**し、θと誤差だけを次行動へ引継ぐ。Case A・右α=β=0、右ε=35M/f0=49000、native dt1e-7、x0=.02cm/D=.01、20×10ms、従来フィルタ、50kHz10000sample。元の物理式/固定係数/library/音響誤差実装を変更していない。

J=.75E_spec+.25E_env、E_total=E_spec+E_env。Bの環境returnはgamma1によりJ0−J64（Replayのfloat32丸めは別）となる。SACのentropy項はこの等式とは別であり、A/Bの累積報酬の大小では比較しない。報酬のクリップ/追加罰則/scale/終端bonusなし。無音判定と末尾20ms std/Targetpeak>.05の持続proxyは元の実装と同じ。

数値失敗の候補は既存と同じゼロ埋め診断音とJ/E_total=1e6を用い、元のfiniteなE_spec/E_envを観測する。非有限や既存数値停止基準では失敗保存する。64stepはterminated=True、truncated=False、終端bootstrapなし。最終autoresetでは未使用の65番目の初期音を生成しない。全Replayで終端観測・done・timeouts=0を検査した。

SAC Actor/Critic128×128 ReLU、全3LR3e-4、auto_0.01/target_entropy−3、batch32/buffer50000/warmup16/gamma1/train_freq1/gradient_steps1/tau.005/target更新1/CPU各1thread。#26と実効設定を全照合し、Actor入力6/Critic入力9は今回の観測変更として明記した。正式12runの設定変更・再始動・seed選別はない。起動時に各runの開始前に終了したドライバ1件は[起動記録](launch_attempt_no_training.json)に0行動として残し、持続するforeground実行へ切替えた。

## Final・Selected・posthoc・発見と保持

0,512,...4096の9 checkpointを全更新後に評価。各条件中点を固定し、deterministic Actorで64行動。Final=4096終端、Selected=終端Jの最初min、posthoc=終端E_totalの最初min。training_bestは4096学習候補の最初minJ、final_rollout_bestは最終Actorの65実測点（初期音を含む）の最初minJで、Actor終端とは別である。checkpoint間の補間で到達時刻を主張していない。

{allmetrics}

{chr(10).join(reward_comparison)}

{chr(10).join(discovery)}

上のtraining_best/途中bestとFinalの差は、探索で良い候補を発見することと、決定論的方策が終端で保持することを区別するために示す。今回の結果に応じた追加探索・パラメータ調整・最良checkpointへの復帰は行っていない。

{perseed}

[全役割の誤差・制御CSV](endpoints.csv) / [平均・標本SD](condition_summary.csv) / [9checkpoint終端](checkpoint_endpoints.csv) / [学習episode診断](training_episodes.csv)。

## 初期値と持続発声領域への移動

{movement}

{initials}

{chr(10).join(initial_dependence)}

低/高初期値はf0範囲の10%/90%、ε/p_sは中点。広域のcommonはf0=424500の制限域中点からで、Targetを用いない共通物理初期値である。主結果へ混ぜない。初期から持続していたepisodeと、高域から移動して持続を得たepisodeを区別する。非持続でもDC/過渡成分があり、generated_silentと同義ではない。[全65点の誤差・制御・音hash](evaluation_points.csv)。

![全初期値seed0](figures/episode_all_initials_seed0.png)
![全初期値seed1](figures/episode_all_initials_seed1.png)
![全初期値seed2](figures/episode_all_initials_seed2.png)

広域の共通物理初期値は[seed0](figures/episode_common_start_seed0.png)、[seed1](figures/episode_common_start_seed1.png)、[seed2](figures/episode_common_start_seed2.png)。

## 旧絶対値制御との関係と限界

#26の読み取り参照値は制限域AのFinal E_total=.14745±.10074、広域B=.44885±.00035。旧runは再学習しなかった。旧評価は1行動の絶対値制御、今回は中点から64行動の終端評価であり、観測/episode構造/報酬の時間構造も変わっている。下図の縦軸は同一で、旧33点と今回9点を実測点のまま描く。

![評価方法の違う旧結果との共通誤差参照](figures/learning_absolute_reference.png)

増減制限だけの因果効果とは結論づけない。f0相対刻みは制限域33.3%、広域2.51%であり、絶対変化量を揃えた設計は範囲・相対刻み・初期分布の影響を分離しない。3seed・単一Target・4096行動の予備検証で、最小平均の条件を一般的最適としない。Case B、時変制御、実録音、f0二値化は未実施。

## 音・図の条件

![共通振幅軸の波形と包絡](figures/final_waveform_envelope_all_seeds.png)

[各seedの学習曲線](figures/learning_E_total_by_seed.png)、[E_spec](figures/learning_E_spec.png)、[E_env](figures/learning_E_env.png)、[J](figures/learning_J.png)。SciencePlots science/ieee/no-latex、STIXGeneral/mathtext cm、46/30/29pt、4pt実線、標本SDの薄い帯。平滑化/間引きなし。Targetの正解パラメータ水平線は制御軌跡だけ。

スペクトログラムは旧#26と同じdisplay_psd（10MHz表示resampling、Blackman–Harris、nperseg245760/noverlap184320、0–10kHz、完全窓のみ）、同じTarget全帯域PSD基準・色軸を全条件/seedで共有。波形/包絡/WAVは同じTargetpeakのgainで、個別音量正規化・位相合わせなし。raw NPZは元振幅、WAVは共通gainのfloat32。音圧は校正SPLではなく、f0_lはHzではない。[描画設定](display_settings.json)。

## 実時間・計算会計

{timing}

※learn wallは初期化後のlearn呼出時間で、中点独立評価を含む。全評価wallは初回中点・学習中中点・終了後補足の計であり、両列は重なりを含むため加算しない。総wall/CPUは各workerの計測値。12workerの全体wallは{execution['wall_s']:.1f}秒、独立再生全体wallは{replay['wall_s']:.1f}秒。

実学習{execution['training_actions']}音、reset初期{execution['initial_sounds']}音、中点評価{execution['midpoint_evaluation_sounds']}音、補足{execution['supplemental_sounds']}音、独立再生{replay['sounds']}音。事前oracle/smoke/再生{ledger['preflight_native_sounds']}音とsynthetic native0を分離した。合計{ledger['total_native_sounds']}音、正常時換算{ledger['nominal_native_steps']:,} native step。実試行/完了stepは[run会計](run_accounting.csv)と[総会計](accounting.json)。

## 検証・再現・保存

syntheticの境界/引継ぎ/64終端/Replay/A-B報酬/累積和、標準SACとの全学習器/Replay/RNG一致が成功。独立oracle2音は保存Targetと完全一致・E/J=0で、学習には使用していない。native smoke4本と8checkpointの再生が一致し、その後に正式manifestを凍結した。

正式評価の前後で学習器・optimizer/Replay・global/action/初期値RNG・観測・モードが不変。全{training['transitions_checked']}学習transitionの増減・clip・報酬・終端を保存ログから再構成した。{replay['rollouts']}独立rolloutの全65点の数値と全音hash、初期/終端/途中最良波形が完全一致。[Replay監査](training_audit.json) / [独立再生](replay_audit.json) / [既存保護](protection_audit.json)。

全checkpoint、圧縮された無間引き学習/評価/更新ログ、必要な生音、共通gain WAV、集約図を保存し、同一checkpointのFinal/Selected/posthocモデルは相対リンクで参照する。全評価の中間音は制御と音hashを保存し、初期/終端/途中最良以外を大量重複保存しない。未実施の学習や監査を完了へ置き換えていない。commit/push/Issue投稿は未実施。[再現手順](REPRODUCE.md)。
'''
    (OUT/'REPORT.md').write_text(body)
    (OUT/'README.md').write_text('# Case A逐次増減量制御\n\n[REPORT](REPORT.md) / [事前PLAN](PLAN.md) / [設定](config.json) / [manifest](manifest.json) / [再現](REPRODUCE.md)。\n\n実験ID issue29_incremental_v1_20261201。4条件×3seed。Finalは中点から64行動後のActor終端。\n')
    (OUT/'REPRODUCE.md').write_text('''# 再現とオフライン監査

リポジトリ親から `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/birdsong-mpl Deeplearning/.venv-rl/bin/python -m Deeplearning.issue29_report audit` を実行する。このauditは保存物のみ読み、新規音を生成しない。

学習の実行順はprepare setup→tests synthetic→prepare oracle→tests smoke/replay→prepare freeze→training→analysis tables/replay/protection/accounting→figures all→report finalize。完了済みrun/実験は上書き・再始動しない。物理再生のanalysis replayは8970音を生成するため、既存の完了監査を読み取り確認する際には再実行しない。

新たな再現計算は別checkout/別出力先で実験IDを区別する。manifestにsource/library/probe/Target/PLAN/初期乱数列のhashとversionを固定。executed_sourcesは学習時、analysis_sourcesは集計/描画時のsource。checkpointは推論用のpolicy/target-Critic/entropy重みで、optimizer/Replayの完全再開形式ではない。各音はnative state/delay/filterをリセットし、隣接音の振動状態を引継がない。

Targetは既存domain_diagnosticsのNPZを参照し、target_provenanceに来歴を保存した。全学習音を保存する代わりに制御・誤差・音hash・全ログを保存し、評価の初期/終端/途中最良と学習最良のrawを保持する。モデルの相対リンクと元checkpointを一緒に保存する。
''')


def audit(save=False):
    from .acoustics import distance
    from .issue29_data import target_audio
    from scipy.io import wavfile
    ready();protection(save=save)
    assert read(OUT/'training_audit.json')['passed'] and read(OUT/'replay_audit.json')['passed']
    changed=[];models=0;waves=0;links=0
    for s in summaries():
        path=folder(s['condition'],s['seed'])
        for name,digest in s['artifact_sha256'].items():
            if sha(path/name)!=digest:changed.append(str(path/name))
        models+=len(list((path/'checkpoints').glob('*.pt')))
        if s['status']=='complete':
            with np.load(path/'training_best.npz') as z:
                comp=distance(target_audio(),z['audio'],50000,scale=float(abs(target_audio()).max()))
                assert comp['log_spectral']==s['training_best']['E_spec'] and comp['envelope']==s['training_best']['E_env']
            waves+=1
        for p in path.glob('*.pt'):
            assert p.is_symlink() and p.resolve().is_file();links+=1
    assert not changed,changed
    sound_rows=rows('audio_index.csv');wav_checks=0
    for r in sound_rows:
        with np.load(OUT/r['npz']) as z:
            raw=z['audio']
            rate,actual=wavfile.read(OUT/r['wav'])
            assert rate==50000 and actual.shape==(10000,)
            np.testing.assert_array_equal(actual,(raw*float(r['gain'])).astype(np.float32))
        wav_checks+=1
    for r in rows('endpoints.csv'):
        with np.load(OUT/r['source']) as z:
            wave=z['best_audio'] if r['role']=='final_rollout_best' else z['audio']
            comp=distance(target_audio(),wave,50000,scale=float(abs(target_audio()).max()))
        assert comp['log_spectral']==float(r['E_spec']) and comp['envelope']==float(r['E_env'])
    images=read(OUT/'figures_all.json')
    assert len({r['path'] for r in images})==len(images)
    for r in images:assert sha(OUT/r['path'])==r['sha256'],r['path']
    broken=[]
    for p in OUT.glob('*.md'):
        for url in re.findall(r'\]\(([^)\n]+)\)',p.read_text()):
            if not url.startswith(('http:','https:','#')) and not (p.parent/url.split('#')[0]).exists():broken.append((p.name,url))
    assert not broken,broken
    if (OUT/'artifact_checksums.json').exists():
        for name,h in read(OUT/'artifact_checksums.json').items():assert sha(OUT/name)==h,name
    result=dict(passed=True,checkpoints=models,role_links=links,training_best_acoustic_recomputations=waves,
                endpoint_acoustic_recomputations=len(rows('endpoints.csv')),wav_raw_gain_checks=wav_checks,
                scientific_figures=len(images),
                original_files_checked=read(OUT/'protection_audit.json')['files_checked'],
                broken_links=broken,new_native_sounds=0,new_training_steps=0)
    if save:write(OUT/'audit.json',result)
    print(result,flush=True)
    return result


def finalize():
    protection();accounting();report();audit(save=True)
    for name in ('issue29_analysis.py','issue29_figures.py','issue29_report.py','plot_style.py'):
        d=OUT/'analysis_sources'/name;d.parent.mkdir(exist_ok=True);shutil.copyfile(ROOT/name,d)
    write(OUT/'implementation_checksums.json',{name:sha(ROOT/name) for name in ('issue29_analysis.py','issue29_figures.py','issue29_report.py','plot_style.py')})
    write(OUT/'checksum_policy.json',dict(excluded=['artifact_checksums.json','audit.json','storage_after.json','logs/finalize.log'],
                                         reason='Checksum index/self and mutable audit/storage metadata; finalize log is written after the freeze by this command'))
    write(OUT/'artifact_checksums.json',{str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('artifact_checksums.json','audit.json','storage_after.json','finalize.log')})
    write(OUT/'storage_after.json',dict(files=sum(p.is_file() for p in OUT.rglob('*')),
                                      bytes=sum(p.lstat().st_size for p in OUT.rglob('*') if p.is_file()),
                                      science_images=sum(p.suffix=='.png' for p in OUT.rglob('*'))))
    audit()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('report','audit','finalize'));a=p.parse_args()
    globals()[a.stage]()
