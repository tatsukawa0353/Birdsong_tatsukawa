"""Bounded persistent job: queued resumable runs, separate MAP and final pipeline."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import multiprocessing
import os
import time
import traceback
from .issue32_data import OUT, WARMUPS, TARGETS, SEEDS, BUDGET, CHUNK, folder, read, write, ready
from .issue32_training import run_segment
from .issue32_diagnostics import map_batch


def run(workers=30):
    ready()
    if workers < 1 or workers > 30:
        raise ValueError('Registered resource ceiling is30 one-thread workers')
    tick = time.perf_counter()
    start = datetime.now(timezone.utc).isoformat()
    jobs = [(w, t, s) for w in WARMUPS for t in TARGETS for s in SEEDS]
    queue = deque()
    for w, t, s in jobs:
        path = folder(w, t, s)
        if (path / 'summary.json').exists():
            run_segment(w, t, s, BUDGET)
            continue
        n = read(path / 'restart/latest.json')['step'] if (path / 'restart/latest.json').exists() else 0
        queue.append(('train', (w, t, s, min(BUDGET, (n // CHUNK + 1) * CHUNK))))
    points = read(OUT / 'diagnostics/grid.json')['points']
    pending = [r['index'] for r in points if not (OUT / f'diagnostics/points/{r["index"]:05d}.json').exists()]
    maps = deque(('map', (pending[i:i + 64],)) for i in range(0, len(pending), 64))
    write(OUT / 'job.json', dict(pid=os.getpid(), workers=workers, started_utc=start,
        command='python -m Deeplearning.issue32_run --workers30', persistent_service=True,
        queue_order='All first4096 chunks before later chunks; maximum2 concurrent diagnostic batches',
        log='run.log', status_command='systemctl --user status birdsong-issue32-warmup-v1.service'))
    failures, completed_chunks = [], 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        active = {}
        while queue or maps or active:
            while len(active) < workers and (queue or maps) and not failures:
                map_running = sum(kind == 'map' for kind, args in active.values())
                if maps and map_running < 2:
                    task = maps.popleft()
                elif queue:
                    task = queue.popleft()
                else:
                    break
                kind, args = task
                future = pool.submit(map_batch if kind == 'map' else run_segment, *args)
                active[future] = task
            if not active:
                break
            done, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                kind, args = active.pop(future)
                try:
                    result = future.result()
                    if kind == 'train':
                        if result['status'] not in ('running', 'complete'):
                            raise RuntimeError(str(result.get('failure', result['status'])))
                        completed_chunks += 1
                        w, t, s, stop = args
                        if stop < BUDGET:
                            queue.append(('train', (w, t, s, min(BUDGET, stop + CHUNK))))
                except Exception as exc:
                    failures.append(dict(kind=kind, args=args, error=str(exc), traceback=traceback.format_exc()))
            write(OUT / 'job_progress.json', dict(status='failed_draining' if failures else 'running',
                completed_chunks=completed_chunks, complete_runs=sum((folder(*j) / 'summary.json').exists() for j in jobs),
                completed_map_points=sum((OUT / f'diagnostics/points/{r["index"]:05d}.json').exists() for r in points),
                active_workers=len(active), pending_train_chunks=len(queue), pending_map_batches=len(maps),
                elapsed_s=time.perf_counter() - tick, failures=failures))
            if failures:
                queue.clear()
                maps.clear()
    summaries = [read(folder(*j) / 'summary.json') for j in jobs if (folder(*j) / 'summary.json').exists()]
    execution = dict(registered_runs=72, complete_runs=sum(r['status'] == 'complete' for r in summaries),
        failed_runs=len(failures), unfinished_runs=72 - len(summaries), workers=workers,
        started_utc=start, finished_utc=datetime.now(timezone.utc).isoformat(), wall_s=time.perf_counter() - tick,
        training_candidates=sum(r['training']['episodes'] for r in summaries),
        independent_evaluations=sum(r['evaluation']['episodes'] for r in summaries), failures=failures)
    write(OUT / 'execution.json', execution)
    if failures or len(summaries) != 72:
        (OUT / 'REPORT.md').write_text('# Issue32・計算は未完了\n\n失敗/中断を記録して停止した。完了とみなさない。[実行記録](execution.json)。\n')
        raise RuntimeError('Unfinished/failed runs preserved; see execution.json')
    try:
        from .issue32_analysis import finalize
        finalize(workers=min(workers, 12))
    except Exception as exc:
        write(OUT / 'postprocessing_failure.json', dict(error=str(exc), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=30)
    run(parser.parse_args().workers)
