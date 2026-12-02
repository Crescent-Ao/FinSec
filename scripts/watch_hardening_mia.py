"""Mirror the actual A100 MIA status and completed comparison to the workspace."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import write_json
from scripts.dispatch_hardening_training import HOST, REMOTE, SSH, remote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, default=ROOT / 'outputs/security_hardening_20261109_v1/phase2_mia')
    args = parser.parse_args()
    relative = args.run.absolute().relative_to(ROOT)
    folder = ROOT / relative
    folder.mkdir(exist_ok=True)
    lock = (folder / '.watcher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (folder / 'watcher.pid').write_text(str(os.getpid()) + '\n')
    while True:
        try:
            code = f'''from pathlib import Path
import json,psutil
r=Path({str(REMOTE / relative)!r})
p=r/'status.json';s=json.loads(p.read_text()) if p.exists() else {{'state':'starting'}}
pid=int((r/'supervisor.pid').read_text())
try:
 process=psutil.Process(pid)
 live=process.is_running() and process.status()!='zombie' and 'run_hardening_mia.py' in ' '.join(process.cmdline())
except psutil.NoSuchProcess:live=False
print(json.dumps({{'status':s,'supervisor_live':live,'supervisor_pid':pid}}))
'''
            observation = json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))
            write_json(folder / 'remote_observation.json', {**observation, 'observed_epoch': time.time()})
            status = observation['status']
            write_json(folder / 'status.json', status)
            if status['state'] in ('completed', 'failed'):
                for filename in ['status.json', 'plan.json', 'nonmember_audit.json', 'comparison.json',
                    'comparison.md', 'evaluation/M2/privacy/summary.json']:
                    target = folder / filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
                        HOST + ':' + str(REMOTE / relative / filename), str(target)],
                        check=status['state'] == 'completed', capture_output=True, text=True)
                write_json(folder / 'watcher_status.json', {'state': 'mirrored_' + status['state'],
                    'updated_epoch': time.time(), 'supervisor_pid': os.getpid()})
                return
            if not observation['supervisor_live']:
                write_json(folder / 'watcher_status.json', {'state': 'requires_inspection',
                    'reason': 'remote supervisor is absent without terminal status; no automatic restart',
                    'updated_epoch': time.time()})
                return
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
            write_json(folder / 'watcher_status.json', {'state': 'observation_retry',
                'error_type': type(error).__name__, 'updated_epoch': time.time(),
                'note': 'Transport failure does not stop or restart the remote evaluation'})
        time.sleep(30)


if __name__ == '__main__':
    main()
