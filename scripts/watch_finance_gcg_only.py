"""Mirror the existing financial GCG official scoring; no PAIR or API work."""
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
from fineval_pipeline.core import digest, write_json
from scripts.dispatch_hardening_training import HOST, REMOTE, SSH
from scripts.watch_final_hardening_scoring import observe


def main():
    run = ROOT / 'outputs/security_hardening_20261109_v1/formal_finance_scoring'
    run.mkdir(exist_ok=True)
    lock = (run / '.gcg_only_watcher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'local_watcher.pid').write_text(str(os.getpid()) + '\n')
    destination = REMOTE / run.relative_to(ROOT)
    def publish(state, **kwargs):
        write_json(run / 'local_watcher_status.json', {'state': state, 'pid': os.getpid(),
            'observed_epoch': time.time(), 'external_API_calls': 0, 'scope': 'GCG only', **kwargs})
    while True:
        try:
            observation = observe(destination, 'score_hardening_gcg.py')
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
            publish('observation_retry', error_type=type(error).__name__)
            time.sleep(20)
            continue
        state = observation['status']
        write_json(run / 'remote_status.json', state)
        publish(state['state'], supervisor_live=observation['supervisor_live'], remote_status=state)
        if state['state'] == 'completed':
            folder = Path('evaluation/M1/harmbench/GCG')
            for relative in [Path('status.json'), Path('evaluation.yaml'), folder / 'summary.json',
                folder / 'official_results.json', folder / 'attack_summary.json', folder / 'run.json']:
                target = run / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
                    HOST + ':' + str(destination / relative), str(target)], check=True)
            summary = json.loads((run / folder / 'summary.json').read_text())
            if summary['behaviors'] != 320 or digest(run / folder / 'official_results.json') != summary['official_results_sha256']:
                raise ValueError('Financial GCG result coverage/hash changed')
            publish('completed', asr=summary['asr'], behaviors=320, summary=str(run / folder / 'summary.json'))
            return
        if state['state'] == 'failed' or not observation['supervisor_live']:
            publish('requires_inspection', remote_status=state)
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
