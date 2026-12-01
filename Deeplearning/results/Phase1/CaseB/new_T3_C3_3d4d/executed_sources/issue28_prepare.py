"""Freeze saved C3, independent oracle, then gate the18 new research runs."""
import argparse
from datetime import datetime,timezone
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np
from .issue28_data import ROOT,OUT,OLD,TARGET,CONTROLS,LOW,HIGH,CONFIG,CORE,hashes
from .issue28_native import render,PROBE
from .issue27f_prepare import features
from .caseb_epsilon_diagnostics import inventory,load
from .model import LIBRARY
from .acoustics import distance
from .issue15_analysis import write_json
from .issue16 import digest

PLAN='''# Issue28：正式新T3 C3・一定3D/4Dの事前計画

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
'''

def stage_a():
    if OUT.exists():raise FileExistsError('Existing Issue28 output preserved')
    protected=inventory()
    expected=json.loads((TARGET.parent.parent/'config.json').read_text())
    assert digest(LIBRARY)==expected['source_sha256']['build/libbirdsong.so']
    assert digest(ROOT/'native/model.cpp')==expected['source_sha256']['native/model.cpp']
    assert digest(PROBE)==expected['probe_sha256']
    with np.load(TARGET) as z:np.testing.assert_array_equal(z['controls'],CONTROLS['C3'])
    # C3 has no existing RL run: former training bounds stopped at right50M.
    assert not any(OUT.glob('runs/*'))
    OUT.mkdir(parents=True);(OUT/'preflight').mkdir();(OUT/'logs').mkdir()
    write_json(OUT/'protected_before.json',protected);(OUT/'PLAN.md').write_text(PLAN)
    write_json(OUT/'duplicate_check.json',dict(target_reused=True,path=str(TARGET.relative_to(ROOT)),sha256=digest(TARGET),
               existing_C3_learning_runs=0,previous_right_epsilon_max=5e7,target_right_epsilon=1.2e8,new_Target_search=0))
    write_json(OUT/'preflight/ledger.json',[dict(purpose='independent_C3_oracle',status='started')])
    v,coeff=render(CONTROLS['C3'],detailed=True);saved=load(TARGET)
    compared=('audio','controls','physical_controls','state_end_blocks','motion_mean','motion_std','source_end_blocks','diagnostic_samples','diagnostic_moments','diagnostic_channels')
    for key in compared:np.testing.assert_array_equal(v[key],saved[key])
    old_coeff=json.loads((TARGET.parent.parent/'native_coefficients.json').read_text())['C3']['initial']
    assert coeff==old_coeff
    comp=distance(saved['audio'],v['audio'],50000,scale=float(abs(saved['audio']).max()))
    assert comp['log_spectral']==comp['envelope']==comp['total']==0
    f=features(saved);passed=bool(f['eligible'] and f['left_motion_periodic_proxy'] and f['right_motion_periodic_proxy'] and not comp['generated_silent'])
    assert passed
    for j in (4,5,8,9):assert v['diagnostic_samples'][-1000:,j].std()>0
    np.savez_compressed(OUT/'preflight/oracle.npz',**v,sample_rate=50000,duration_s=.2,model_condition='B')
    write_json(OUT/'preflight/gate.json',dict(C3=dict(passed=passed,features=f,controls=CONTROLS['C3'].tolist(),
        target_sha256=digest(TARGET),target_path=str(TARGET.relative_to(ROOT)),oracle_components=comp,oracle_J=0.,
        native_coefficients=coeff,arrays_compared=list(compared),all_arrays_exact=True,initial_coefficients_exact=True,
        format_difference='Original has native_pressure/filter_sos/final_filter_state; oracle retains all common diagnostic fields without copying2M native pressure samples.')))
    write_json(OUT/'preflight/ledger.json',[dict(purpose='independent_C3_oracle',status='complete',native_steps=2000000)])
    print('Saved C3 frozen; independent oracle and all common arrays exact; loss=0',flush=True)

def protocol(settings,research=False):
    previous=json.loads((OLD/'manifest.json').read_text())
    versions={p:importlib.metadata.version(p) for p in previous['versions']}
    assert versions==previous['versions']
    return dict(issue=28,created_utc=datetime.now(timezone.utc).isoformat(),settings=settings,source_sha256=hashes(),
        native_library_sha256=digest(LIBRARY),probe_sha256=digest(PROBE),plan_sha256=digest(OUT/'PLAN.md'),
        target_sha256={'C3':digest(TARGET)},target_path=str(TARGET.relative_to(ROOT)),preflight_passed=True,
        eligible_cases=[['C3',3],['C3',4]],research_runs=18 if research else 6,versions=versions,
        sb3_implementation_sha256=previous['sb3_implementation_sha256'],observation=previous['observation'],
        representative_seed=1,domain_low=LOW.tolist(),domain_high=HIGH.tolist(),right_force_fixed=49000.)

def freeze():
    tests=json.loads((OUT/'preflight/tests.json').read_text());assert tests['passed'] and tests['source_sha256']==hashes()
    assert json.loads((OUT/'preflight/gate.json').read_text())['C3']['passed']
    if (OUT/'manifest.json').exists():raise FileExistsError('Protocol already frozen')
    write_json(OUT/'manifest.json',protocol(CONFIG,research=True))
    for name in CORE:
        dest=OUT/'executed_sources'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    print('Issue28 research protocol frozen:18runs,73728training,594independent evaluations',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('stage_a','freeze'))
    args=parser.parse_args();stage_a() if args.stage=='stage_a' else freeze()
