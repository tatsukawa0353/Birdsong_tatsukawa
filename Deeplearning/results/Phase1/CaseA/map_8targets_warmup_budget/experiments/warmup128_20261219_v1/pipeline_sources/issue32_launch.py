"""Launch outside the sandbox PID namespace, detached from SSH and its TTY."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .issue32_data import ROOT, OUT, sha, write, read


def probe():
    """No physical calculation; observable after the launching shell has exited."""
    for i in range(10):
        write(OUT / 'preflight/persistence_probe.json', dict(pid=os.getpid(), ppid=os.getppid(),
            sid=os.getsid(0), tty=[os.isatty(fd) for fd in (0, 1, 2)], heartbeat=i,
            cgroup=Path('/proc/self/cgroup').read_text(), complete=i == 9,
            launcher_source_sha256=sha(ROOT / 'issue32_launch.py')))
        time.sleep(1)


def launch(kind, workers=30):
    if kind == 'study':
        from .issue32_data import ready
        ready()
        manifest = read(OUT / 'pipeline_manifest.json')
        for name, h in manifest['source_sha256'].items():
            assert sha(ROOT / name) == h
        if (OUT / 'launcher.json').exists():
            raise FileExistsError('Existing launch retained; inspect the recorded PID before resuming')
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', MPLCONFIGDIR='/tmp/birdsong-mpl-issue32')
    command = (['/usr/bin/nohup', sys.executable, '-m', 'Deeplearning.issue32_launch', 'probe'] if kind == 'probe'
               else ['/usr/bin/nohup', sys.executable, '-m', 'Deeplearning.issue32_run', '--workers', str(workers)])
    logfile = OUT / ('preflight/persistence_probe.log' if kind == 'probe' else 'run.log')
    with logfile.open('ab', buffering=0) as log:
        process = subprocess.Popen(command, cwd=ROOT.parent, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    receipt = dict(pid=process.pid, started_utc=datetime.now(timezone.utc).isoformat(),
        command=command, cwd=str(ROOT.parent), log=str(logfile), mode='nohup+setsid',
        status_command=f'ps -p {process.pid} -o pid,ppid,etime,stat,args',
        no_terminal=True, logind_KillUserProcesses=False, cgroup_outside_user_manager=True,
        server_configuration_changed=False, launcher_sha256=sha(ROOT / 'issue32_launch.py'))
    if kind == 'study':
        for _ in range(30):
            if process.poll() is not None:
                raise RuntimeError(f'Study exited during launch; see {logfile}')
            if (OUT / 'job.json').exists():
                job = read(OUT / 'job.json')
                assert job['pid'] == process.pid
                job.update(persistent_service=False, persistent_mode='nohup+setsid',
                           status_command=receipt['status_command'], launcher='launcher.json')
                write(OUT / 'job.json', job)
                break
            time.sleep(1)
        else:
            raise RuntimeError('No driver start receipt; running process preserved for inspection')
    write(OUT / ('preflight/probe_launcher.json' if kind == 'probe' else 'launcher.json'), receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('launch-probe', 'launch-study', 'probe'))
    parser.add_argument('--workers', type=int, default=30)
    args = parser.parse_args()
    if args.stage == 'probe':
        probe()
    else:
        launch('probe' if args.stage == 'launch-probe' else 'study', args.workers)
