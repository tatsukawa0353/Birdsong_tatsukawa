"""Prospective budget/grid, preserved existing results and input/preflight gates."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import shutil
import subprocess
import numpy as np
from .issue32_data import (ROOT, OUT, PURPOSE, EXPERIMENT, BASE, PREVIOUS, CORE, WARMUPS,
    TARGETS, SEEDS, LOW, HIGH, BUDGET, HORIZONS, config, diagnostic_grid,
    hashes, sha, wave_sha, read, write, target_path, target_data)

PLAN = '''# Issue32・MAP8音の長期学習とwarmup比較：事前固定計画

2026-12-19 JST。experiment_id=warmup128_20261219_v1。
2層128×128 SACでwarmup16/256/1024×8Target×seed0/1/2=72新規run。
各16384候補（warmupを含む）、計1179648学習音。評価は0,128,...,16384の
129点/run、計9288音。同じrunの4096/8192/16384を比較し、別学習しない。
Finalは各時点の更新後Actor。Selectedはその時点以前の独立評価の最初minJ。
未来の評価を過去のSelectedへ使わない。学習候補minJとminE_totalは別に保存。

#30/#31の保存Target・hash・全条件と元モデルを読み取り専用で再利用する。
変更する学習条件は総試行数とwarmupのみ。NN/optimizer/Replay/envは独立初期化。
Case A、右alpha=beta=0、epsilon_r=35M、f0_r=49000、x0=.02cm、D=.01。
学習は一定3D絶対値、epsilon_l25..50M、ps2.5..4M、f0_l49000..800000。
f0_lは外力係数で音響F0 Hzではない。正解f0を固定/教師投入しない。
初期状態/遅延/音響フィルタreset、dt1e-7、.20s/50kHz、音響設定/正規化を継承。
SAC/MlpPolicy/ReLU、lr3e-4、batch32、gamma1、buffer50000、train_freq1、
gradient_steps1、auto_0.01、target_entropy=-3、tau.005、target更新1。
J=.75E_spec+.25E_env、reward=-J、E_total=E_spec+E_env。
最終optimizer更新回数は16368/16128/15360。更新数固定の比較ではない。

旧factoryをそのまま使用し、warmup以外の実効設定・実層構成・初期重みを照合。
warmupの実際の行動列/Replay/学習開始/更新数は合成banditで3条件を検証。
実物理スモークはw16の128候補を連続とSIGTERM→保存→復元の2回、w256/1024を
各64候補。合計384学習音+10評価+6モデル再生+T1 oracle1=401音を予定し、
失敗/追加があれば実際の会計を残す。研究runへ混入させない。
w16の128prefixを#30の同じT6/seed0の行動・報酬・Actor・全学習器と照合し、
正式A全24runでも4096prefixを#30の同Target/seedに完全照合する。
総step依存のprogress値は違うがLRは定数であることを実測署名で確認する。

4096候補のchunkでrunをキュー実行し、checkpointから同一runを継続する。
途中1024試行ごととchunk終了に、NN/targetNN・全optimizer・entropy・Replay・
Python/NumPy/Torch/action/env RNG・step・履歴・選択状態・会計を原子的に保存。
復元直後の全学習器署名と、短い中断後の続行を連続実行にbit一致検証する。
chunk中も全体のprogress基準は16384、LR変更なし。独立評価/保存の前後で
学習器/Replay/RNG不変を確認。復旧が不一致なら正式開始しない。
再開用checkpointは必要なhorizon状態と最新2世代を保持し、それより古い一時
世代は新世代をhash確認してから旧→新・理由・容量・SHA256を記録して整理。
完了run/pointと既存成果の上書き・重複計算なし。数値失敗を再seedしない。

ホスト32 CPU/約251GiBの範囲で最大30 worker、各1thread、CPUデバイス。
診断も同じpoolへ入れ、当初は診断2枠と学習28枠を目安にする。
利用可能なsystemd userの永続サービスを事前テストし、ログアウト継続条件、
unit/PID/ログ/監視コマンドを記録する。VS Code/SSHの子プロセスにはしない。
完了後に同じサービスが集計・図・独立再生・監査・REPORTまで自動実行する。
障害時は失敗と未実行を明記して停止し、成功にはしない。

## 独立T1診断（学習へ絶対に入力しない）

diag grid.jsonに全点を実行前に列挙し、重複を一本化する。
f0断面は49000/100000/700000。粗格子epsilon25..50Mを1M、ps2.5..4Mを.1M。
細格子epsilon25..30Mを.25M、ps2.5..2.9Mを.02M。
f0方向はepsilon=[25.5,26,26.5,27,28]M、ps=[2.55,2.6,2.65,2.7,2.8]M、
f0=[49000,49010,49025,49050,49100,49250,49500,50000,50500,51000,52000,
54000,58000,65000,80000,100000,200000,400000,700000,800000]。
正確なunion点数はgrid.json/config.jsonで固定し、その数を物理計算予算の上限とする。
前実験の同じ物理条件・完全一致制御の保存波形を探索し、使える点は再計算しない。
他Target用の既存誤差値は転用せず、その保存波形に対しT1誤差を診断計算する。
T1正解は事前oracleで1回再確認。真値はAgentへ渡さない。
新計算波形と全点のE_total/J/E_spec/E_env・持続proxy・異常・実制御・hashを保持。
格子未計算値の捏造・発声の補間判定はしない。3D候補の断面への投影は明示。
過去T1は#30の3runと#31の3/4層6runを使用し、同じ2層を二重計上しない。
warmup/学習後/区間別の分布、低誤差候補、持続数、entropy/分散とActor保持を集計。
真値がtanh下限境界にある点、解の近傍の幅、探索/保持/報酬/Qの仮説を区別する。
診断を見ても進行中72runの条件・選択基準は変更しない。

## 評価と図

各horizonのFinal/Selected全seed、平均±標本SD(ddof1)、全8音平均・最悪Target、
持続数、<=.10 run/全seed達成Target数、初到達と最後1024試行の変動を比較。
全24runのFinal<=.10の達否を明示。閾値は聴覚的90%一致ではない。
同seed差は探索的3seed比較。共通のwarmup/予算を検討し、Target別選択はしない。
F0/SE/HNR/SCIは従来定義で保存値を再利用し、NA/旧SE0のgateを区別する。
16384のFinal/Selectedは8Target×3warmup×2役割=48枚の2×2spectrogram。
#31改訂版を継承し軸/目盛46pt、全小図両軸/目盛、28×26inch、実時刻
.012288..184320s、0..10kHz、同Target最大PSD/magma/-70..10dBを共用する。
STFT/時刻を変更せず、図のための再学習なし。評価損失は元の0..20s。
学習曲線は全129点、0..16384、全条件実線・薄い標本SD帯、平滑化/間引きなし。
共通plot_style.context、STIXGeneral/cm、他の軸46/目盛30/凡例29pt、線幅4。
計算後、既存成果/hash/リンク・保存波形からの図・独立モデル再生を監査する。
commit/push/外部投稿/旧ファイルの削除なし。GCRL/他手法/転移/Case Bは未実施。
'''


def setup():
    from .model import LIBRARY
    if OUT.exists():
        raise FileExistsError('Existing experiment retained')
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT, text=True)
    files = {ROOT / p for p in tracked.split('\0') if p}
    files.update(p for base in ('results', 'reports') for p in (ROOT / base).rglob('*') if p.is_file())
    files.add(LIBRARY)
    records = [dict(path=str(p.relative_to(ROOT)), sha256=sha(p), bytes=p.stat().st_size,
        symlink=p.readlink().as_posix() if p.is_symlink() else None)
        for p in sorted(files) if p.is_file() and p != ROOT / 'results/README.md']
    write(OUT / 'protected_before.json', dict(files=records,
        head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        git_status=subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True)))
    (OUT / 'results_README_before.txt').write_bytes((ROOT / 'results/README.md').read_bytes())
    (OUT / 'PLAN.md').write_text(PLAN)
    grid = diagnostic_grid()
    write(OUT / 'diagnostics/grid.json', grid)
    write(OUT / 'config.json', dict(experiment_id=EXPERIMENT, settings={str(w): config(w) for w in WARMUPS},
        horizons=list(HORIZONS), seeds=list(SEEDS), target_sha256={t: sha(target_path(t)) for t in TARGETS},
        diagnostic_unique_points=grid['unique_points'], diagnostic_maximum_new_physical_sounds=grid['unique_points'],
        preflight_planned_native_sounds=401, training_candidates=72 * BUDGET, evaluation_sounds=72 * 129,
        domain_low=LOW.tolist(), domain_high=HIGH.tolist(), goal_conditioning=False, transfer=False))
    (OUT / 'REPORT.md').write_text('# Issue32・MAP8長期学習（事前検証中）\n\n正式計算未開始。[固定計画](PLAN.md)。\n')
    (PURPOSE / 'README.md').write_text('# Case A・MAP8音のwarmupと学習予算\n\n'
        f'[実験 {EXPERIMENT}](experiments/{EXPERIMENT}/REPORT.md)。72run、warmup16/256/1024、16384試行。\n')
    print(f'Protected {len(records)} existing files; diagnostic union={grid["unique_points"]}', flush=True)


def verify():
    import torch
    from .issue30_data import ready as baseline_ready
    from .issue31_data import ready as previous_ready
    from .issue32_training import make_agent
    from .issue31_training import network_geometry
    from .issue14 import learner_signature, effective_hyperparameters
    from .issue30_env import MapTargetEnv
    from .issue24_data import sb3_hashes
    from .model import LIBRARY
    from .issue32_diagnostics import catalogue
    torch.set_num_threads(1)
    baseline_ready()
    previous_ready()
    for row in read(PREVIOUS / 'artifact_inventory.json')['files']:
        assert sha(PREVIOUS / row['path']) == row['sha256']
    assert read(BASE / 'manifest.json')['sb3_implementation_sha256'] == sb3_hashes()
    target_checks, run_checks = [], []
    for t, truth in TARGETS.items():
        y, c = target_data(t)
        np.testing.assert_array_equal(c, truth)
        diag = next(r for r in read(BASE / 'targets/diagnostics.json')['targets'] if r['target'] == t)
        assert sha(target_path(t)) == diag['file_sha256'] and wave_sha(y) == diag['audio_sha256']
        target_checks.append(dict(target=t, sha256=sha(target_path(t)), audio_sha256=wave_sha(y)))
        for seed in SEEDS:
            path = BASE / f'runs/{t}/seed_{seed}'
            summary = read(path / 'summary.json')
            for name, h in summary['artifact_sha256'].items():
                assert sha(path / name) == h
            run_checks.append(dict(target=t, seed=seed, passed=True))
    env = MapTargetEnv('T6')
    geometries = []
    try:
        for w in WARMUPS:
            for seed in SEEDS:
                agent = make_agent(w, seed, env)
                old = read(BASE / f'runs/T6/seed_{seed}/summary.json')
                actual = __import__('json').loads(__import__('json').dumps(effective_hyperparameters(agent)))
                assert dict(actual, learning_starts=16) == old['effective_hyperparameters']
                assert learner_signature(agent)['policy_sha256'] == old['initial']['learner_before']['policy_sha256']
                assert agent.replay_buffer.size() == 0
                geometries.append(dict(warmup=w, seed=seed, network=network_geometry(agent, 2), effective=actual))
    finally:
        env.close()
    reused = catalogue()
    grid = read(OUT / 'diagnostics/grid.json')
    write(OUT / 'preflight/baseline_audit.json', dict(passed=True, target_checks=target_checks,
        baseline_runs=run_checks, geometry=geometries, previous_inventory_hashes_verified=True,
        diagnostic_points=grid['unique_points'], reused_physical_points=len(reused),
        planned_new_map_sounds=grid['unique_points'] - len(reused), native_sounds=0))
    write(OUT / 'preflight/protocol.json', dict(preflight_passed=False, source_sha256=hashes(),
        target_sha256={t: sha(target_path(t)) for t in TARGETS}, native_library_sha256=sha(LIBRARY),
        settings={str(w): config(w) for w in WARMUPS}, plan_sha256=sha(OUT / 'PLAN.md'),
        grid_sha256=sha(OUT / 'diagnostics/grid.json'), sb3_implementation_sha256=sb3_hashes()))
    print('Baseline targets/settings/weights and old results verified', flush=True)


def freeze():
    from .issue32_data import inputs
    for name in ('unit_tests.json', 'smoke_audit.json', 'persistence_audit.json'):
        assert read(OUT / 'preflight' / name)['passed'], name
    protocol = inputs(read(OUT / 'preflight/protocol.json'))
    assert read(OUT / 'preflight/baseline_audit.json')['passed']
    if (OUT / 'manifest.json').exists():
        raise FileExistsError('Frozen protocol retained')
    protocol.update(preflight_passed=True, created_utc=datetime.now(timezone.utc).isoformat(),
        registered_runs=72, experiment_id=EXPERIMENT, issue=32,
        versions={n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'torch', 'stable-baselines3', 'gymnasium')})
    for name in CORE:
        dest = OUT / 'executed_sources' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    write(OUT / 'manifest.json', protocol)
    print('72-run protocol frozen', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('setup', 'verify', 'freeze'))
    globals()[parser.parse_args().stage]()
