"""Read-only baseline audit, prospective protocol and separate native smokes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import importlib.metadata
import multiprocessing
import shutil
import subprocess
import time
import numpy as np
from .issue31_data import (ROOT, OUT, PURPOSE, EXPERIMENT, BASE, CORE, DEPTHS, NEW_DEPTHS,
                           TARGETS, SEEDS, LOW, HIGH, config, hashes, sha, wave_sha,
                           read, write, folder, target_data, target_path)

PLAN = '''# MAP8音・SAC隠れ層数比較：事前固定計画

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
'''


def setup():
    from .model import LIBRARY
    if OUT.exists():
        raise FileExistsError('Existing experiment preserved')
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT, text=True)
    files = {ROOT / p for p in tracked.split('\0') if p}
    files.update(p for base in ('results', 'reports') for p in (ROOT / base).rglob('*') if p.is_file())
    files.add(LIBRARY)
    records = [dict(path=str(p.relative_to(ROOT)), sha256=sha(p), bytes=p.stat().st_size,
                    symlink=p.readlink().as_posix() if p.is_symlink() else None)
               for p in sorted(files) if p.is_file() and p != ROOT / 'results/README.md']
    write(OUT / 'protected_before.json', dict(
        head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        git_status_before=subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        files=records))
    (OUT / 'results_README_before.txt').write_bytes((ROOT / 'results/README.md').read_bytes())
    (OUT / 'PLAN.md').write_text(PLAN)
    write(OUT / 'config.json', dict(experiment_id=EXPERIMENT,
        settings_by_depth={str(d): config(d) for d in DEPTHS}, baseline=str(BASE.relative_to(ROOT)),
        targets={t: c.tolist() for t, c in TARGETS.items()}, seeds=list(SEEDS),
        domain_low=LOW.tolist(), domain_high=HIGH.tolist(), threshold=.1,
        new_runs=48, baseline_retraining=False, goal_conditioning=False, transfer=False))
    (OUT / 'REPORT.md').write_text('# MAP8音・SAC深さ比較（事前検証中）\n\n正式学習未開始。[事前計画](PLAN.md)。\n')
    (PURPOSE / 'README.md').write_text(
        '# Case A・MAP8音のSAC隠れ層数比較\n\n'
        f'[実験 {EXPERIMENT}](experiments/{EXPERIMENT}/REPORT.md) — 幅128固定、2/3/4層。'
        '既存2層24runを参照し、3/4層48runを追加する。\n')
    print(f'Protected {len(records)} existing files; prospective plan saved', flush=True)


def verify():
    import torch
    from .issue30_data import ready as baseline_ready
    from .issue30_training import load_checkpoint
    from .issue31_training import make_agent, network_geometry
    from .issue30_env import MapTargetEnv
    from .issue14 import learner_signature, effective_hyperparameters
    from .issue24_data import sb3_hashes
    from .model import LIBRARY
    torch.set_num_threads(1)
    baseline = baseline_ready()
    assert baseline['sb3_implementation_sha256'] == sb3_hashes()
    assert read(BASE / 'config.json')['settings'] == config(2)
    assert read(BASE / 'execution.json')['complete_runs'] == 24
    diagnostics = read(BASE / 'targets/diagnostics.json')
    targets, runs, geometry = [], [], {}
    for t, controls in TARGETS.items():
        y, c = target_data(t)
        np.testing.assert_array_equal(c, controls)
        assert y.shape == (10000,) and np.isfinite(y).all()
        row = next(r for r in diagnostics['targets'] if r['target'] == t)
        assert wave_sha(y) == row['audio_sha256'] and sha(target_path(t)) == row['file_sha256']
        targets.append(dict(target=t, path=str(target_path(t).relative_to(ROOT)),
                            sha256=sha(target_path(t)), audio_sha256=wave_sha(y), regenerated=False))
        for seed in SEEDS:
            path = folder(2, t, seed)
            summary = read(path / 'summary.json')
            assert summary['status'] == 'complete' and summary['training']['episodes'] == 4096
            assert summary['independent_policy_evaluations'] == 33
            for name, h in summary['artifact_sha256'].items():
                assert sha(path / name) == h, str(path / name)
            for role in ('final', 'selected'):
                agent, _ = load_checkpoint(path / f'{role}.pt')
                assert network_geometry(agent, 2) == summary['network_geometry']
            runs.append(dict(target=t, seed=seed, passed=True, models_checked=2,
                             summary_sha256=sha(path / 'summary.json')))
    env = MapTargetEnv('T6')
    try:
        for d in DEPTHS:
            for seed in SEEDS:
                agent = make_agent(d, seed, env)
                g = network_geometry(agent, d)
                previous = read(folder(2, 'T6', seed) / 'summary.json')
                effective = read_json(effective_hyperparameters(agent))
                assert dict(effective, net_arch=[128, 128]) == previous['effective_hyperparameters']
                assert agent.replay_buffer.size() == 0
                assert all(not opt.state for opt in (agent.actor.optimizer, agent.critic.optimizer, agent.ent_coef_optimizer))
                if d == 2:
                    assert learner_signature(agent)['policy_sha256'] == previous['initial']['learner_before']['policy_sha256']
                geometry[f'depth{d}_s{seed}'] = dict(geometry=g, effective_hyperparameters=effective,
                    initial_policy_sha256=learner_signature(agent)['policy_sha256'], empty_replay_and_optimizers=True)
    finally:
        env.close()
    write(OUT / 'preflight/baseline_audit.json', dict(passed=True, targets=targets, runs=runs,
        new_native_sounds=0, baseline_training_sounds=0, actual_models_checked=48,
        geometry=geometry, effective_change=['net_arch', 'parameter_count', 'initial_weights']))
    write(OUT / 'preflight/protocol.json', dict(preflight_passed=False, source_sha256=hashes(),
        target_sha256={t: sha(target_path(t)) for t in TARGETS}, native_library_sha256=sha(LIBRARY),
        plan_sha256=sha(OUT / 'PLAN.md'), settings_by_depth={str(d): config(d) for d in DEPTHS},
        sb3_implementation_sha256=sb3_hashes()))
    print('Baseline24 runs/48 models/8 Target hashes and all effective settings verified', flush=True)


def read_json(value):
    import json
    return json.loads(json.dumps(value))


def smoke_one(depth):
    from .issue31_training import run_one
    return run_one(depth, 'T6', 0, OUT / 'preflight/smoke', smoke=True)


def smoke():
    import torch
    from .issue31_training import load_checkpoint
    from .issue30_env import MapTargetEnv
    from .constant020_env import episode, account
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(smoke_one, NEW_DEPTHS))
    write(OUT / 'preflight/smoke_execution.json', dict(
        runs=len(results), complete=sum(r['status'] == 'complete' for r in results),
        training_sounds=sum(r['training']['episodes'] for r in results),
        evaluation_sounds=sum(r['evaluation']['episodes'] for r in results)))
    assert all(r['status'] == 'complete' for r in results), 'Smoke failed; preserved without retry'
    torch.set_num_threads(1)
    checks, accounting = [], []
    for d in NEW_DEPTHS:
        path = folder(d, 'T6', 0, OUT / 'preflight/smoke')
        summary = read(path / 'summary.json')
        env = MapTargetEnv('T6')
        tick = time.perf_counter()
        try:
            for role in ('final', 'selected', 'posthoc', 'training_best'):
                if role == 'training_best':
                    metrics, values = episode(env, action=summary[role]['action'])
                else:
                    agent, meta = load_checkpoint(path / f'{role}.pt')
                    assert meta['depth'] == d
                    metrics, values = episode(env, agent=agent)
                with np.load(path / f'{role}.npz') as z:
                    for k in ('audio', 'actions', 'physical_controls'):
                        np.testing.assert_array_equal(z[k], values[k])
                assert metrics['weighted_loss'] == summary[role]['weighted_loss']
                assert metrics['acoustic_error'] == summary[role]['acoustic_error']
                checks.append(dict(depth=d, role=role, passed=True, bit_exact=True))
            accounting.append(account(env, time.perf_counter() - tick))
        finally:
            env.close()
    write(OUT / 'preflight/smoke_replays.json', dict(passed=True, checks=checks,
        native_sounds=sum(r['episodes'] for r in accounting), accounting=accounting))


def freeze():
    from .issue31_data import inputs
    assert read(OUT / 'preflight/baseline_audit.json')['passed']
    assert read(OUT / 'preflight/unit_tests.json')['passed']
    assert read(OUT / 'preflight/smoke_replays.json')['passed']
    manifest = inputs(read(OUT / 'preflight/protocol.json'))
    if (OUT / 'manifest.json').exists():
        raise FileExistsError('Frozen protocol preserved')
    manifest.update(preflight_passed=True, experiment_id=EXPERIMENT, issue=31,
        registered_runs=48, baseline_retraining=False, depths=list(DEPTHS), seeds=list(SEEDS),
        targets=list(TARGETS), created_utc=datetime.now(timezone.utc).isoformat(),
        versions={n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'torch', 'stable-baselines3', 'gymnasium')})
    for name in CORE:
        dest = OUT / 'executed_sources' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    write(OUT / 'manifest.json', manifest)
    print('48-run protocol frozen:196608 training +1584 independent evaluation sounds', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('setup', 'verify', 'smoke', 'freeze'))
    globals()[parser.parse_args().stage]()
