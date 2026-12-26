"""Detached, bounded study scheduler and saved-results-only postprocessing entry."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import multiprocessing
import os
import subprocess
import sys
import time
import traceback
from .issue38_training import *



def now():return datetime.now(timezone.utc).isoformat()


def run(workers,post_only=False):
    import fcntl
    lock=(CACHE/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ready()
    jobs=[(c,t,s) for c in ('C','D','A') for t in TARGETS for s in SEEDS]
    start=time.monotonic()
    write(OUT/'job.json',dict(pid=os.getpid(),workers=workers,started_utc=now(),mode='nohup+setsid',post_only=post_only))
    failures=[]
    write(OUT/'job_progress.json',dict(status='training' if not post_only else 'postprocessing',complete_runs=sum((folder(*j)/'summary.json').exists() for j in jobs),failures=[]))
    if not post_only:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            tasks={pool.submit(run_segment,*job,4096):job for job in jobs if not (folder(*job)/'summary.json').exists()}
            for f in as_completed(tasks):
                try:
                    r=f.result()
                    if r['status']!='complete':raise RuntimeError(str(r.get('failure') or r['status']))
                except Exception as exc:
                    failures.append(dict(job=tasks[f],error=str(exc),traceback=traceback.format_exc()))
                    for other in tasks:other.cancel()
                write(OUT/'job_progress.json',dict(status='training',complete_runs=sum((folder(*j)/'summary.json').exists() for j in jobs),failures=failures))
    summaries=[read(folder(*j)/'summary.json') for j in jobs if (folder(*j)/'summary.json').exists()]
    if not post_only:
        write(OUT/'execution.json',dict(new_runs=len(summaries),reused_runs=72,failures=failures,
            training_candidates=sum(r['training']['episodes'] for r in summaries),
            reused_training_candidates=0,
            independent_evaluations=sum(r['evaluation']['episodes'] for r in summaries),
            reused_independent_evaluations=0,
            physical_steps=sum(r['training']['native_steps_attempted']+r['evaluation']['native_steps_attempted'] for r in summaries),
            preflight_sounds=914,wall_s=time.monotonic()-start))
    if failures or len(summaries)!=72:
        write(OUT/'job_progress.json',dict(status='failed',complete_runs=len(summaries),failures=failures))
        raise RuntimeError('Incomplete training; saved checkpoints retained')
    write(OUT/'job_progress.json',dict(status='postprocessing',complete_runs=72))
    try:
        from .issue38_analysis import finalize
        finalize(min(workers,8))
    except Exception as exc:
        write(OUT/'postprocessing_failure.json',dict(error=str(exc),traceback=traceback.format_exc(),time=now()))
        write(OUT/'job_progress.json',dict(status='postprocessing_failed',complete_runs=72))
        raise
    write(OUT/'job_progress.json',dict(status='complete',complete_runs=72,finished_utc=now()))
    files=[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=sha(p)) for p in OUT.rglob('*') if p.is_file() and p.name!='artifact_inventory.json']
    write(OUT/'artifact_inventory.json',dict(files=files,bytes=sum(r['bytes'] for r in files)))
    from .issue38_analysis import capacity as capacity_audit
    capacity_audit('complete')
    print('Issue38 complete',flush=True)


def launch(workers,post_only=False):
    ready()
    if (OUT/'launcher.json').exists():
        old=read(OUT/'launcher.json')
        if Path(f"/proc/{old['pid']}").exists():raise RuntimeError('Existing job PID present')
    env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/birdsong-mpl-issue38',PYTHONDONTWRITEBYTECODE='1')
    command=['/usr/bin/nohup',sys.executable,'-m','Deeplearning.issue38_run','run','--workers',str(workers)]
    if post_only:command.append('--post-only')
    with (OUT/'run.log').open('ab',buffering=0) as log:
        p=subprocess.Popen(command,cwd=ROOT.parent,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    write(OUT/'launcher.json',dict(pid=p.pid,started_utc=now(),command=command,log=str(OUT/'run.log'),
        mode='nohup+setsid',status_command=f'ps -p {p.pid} -o pid,ppid,sid,etime,stat,comm'))
    print('Launched',p.pid,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('run','launch'))
    parser.add_argument('--workers',type=int,default=24)
    parser.add_argument('--post-only',action='store_true')
    args=parser.parse_args()
    assert 1<=args.workers<=30
    (run if args.stage=='run' else launch)(args.workers,args.post_only)
