"""Prepare reviewed preferences, then queue a separate A100 DPO branch."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json
from scripts.dispatch_hardening_training import REMOTE, SSH, HOST, remote


def main():
    root = ROOT / 'outputs/security_hardening_20261109_v1'
    run = root / 'adversarial_dpo_v1'
    run.mkdir(exist_ok=True)
    import fcntl
    lock = (run / '.dispatch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'dispatcher.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'dispatch_status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), **kwargs})
    while True:
        state = json.loads((root / 'preference_refresh_dpo/status.json').read_text())
        if state['state'] in ('completed', 'review_budget_limited'):
            break
        pid = int((root / 'preference_refresh_dpo/supervisor.pid').read_text())
        if state['state'] == 'failed' or not psutil.pid_exists(pid):
            raise RuntimeError('Training preference harvesting failed or exited; inspect before training')
        publish('waiting_for_independent_training_preferences', harvest_state=state['state'])
        time.sleep(15)
    with (run / 'prepare.log').open('a') as output:
        subprocess.run([str(ROOT / '.venv-eval/bin/python'), 'scripts/prepare_adversarial_dpo.py'],
            cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)
    # Keep the active SFT supervisor's source file unchanged until it finishes.
    other = REMOTE / 'outputs/security_hardening_20261109_v1/phase3_corrected_ingestion'
    while True:
        try:
            code = f'from pathlib import Path;print((Path({str(other)!r})/"status.json").read_text())'
            state = json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
            publish('observation_retry', error_type=type(error).__name__)
            time.sleep(20)
            continue
        if state['state'].endswith('_ready_for_attack_refresh') or state['state'] == 'financial_gate_failed':
            break
        if state['state'].endswith('_failed'):
            raise RuntimeError('Inspect the other A100 training failure before queuing DPO')
        publish('waiting_for_SFT_financial_gate', remote_state=state['state'])
        time.sleep(20)
    destination = REMOTE / 'outputs/security_hardening_20261109_v1/adversarial_dpo_v1'
    remote(['mkdir', '-p', destination / 'source_snapshot'])
    subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH), str(run) + '/',
        HOST + ':' + str(destination) + '/'], check=True)
    for name in ['scripts/train_hardening_phase1.py', 'scripts/stage2_swift_entry.py', 'scripts/stage2_audit.py']:
        subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH), str(ROOT / name),
            HOST + ':' + str(REMOTE / name)], check=True)
        subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH), str(ROOT / name),
            HOST + ':' + str(destination / 'source_snapshot' / Path(name).name)], check=True)
    parent = REMOTE / 'outputs/stage2_safety_nf4_sft_dpo_grpo_20261107_v1/dpo/v1-20261107-061541/checkpoint-557'
    command = [str(REMOTE / '.venv-eval/bin/python'), '-u', str(REMOTE / 'scripts/train_hardening_phase1.py'),
        '--run', str(destination), '--parent', str(parent), '--phase-name', 'adversarial_dpo_v1',
        '--algorithm', 'dpo', '--effective-batch', '16', '--capacity-batches', '8', '4', '2', '1',
        '--learning-rate', '1e-6', '--save-steps', '50']
    code = f'''from pathlib import Path
import subprocess,psutil,json,hashlib
r=Path({str(destination)!r});root=Path({str(REMOTE)!r})
assert hashlib.sha256((r/'data_manifest.json').read_bytes()).hexdigest()=={digest(run/'data_manifest.json')!r}
pidfile=r/'supervisor.pid'
if pidfile.exists():
 try:
  p=psutil.Process(int(pidfile.read_text()))
  if 'train_hardening_phase1.py' in ' '.join(p.cmdline()):
   print(json.dumps({{'pid':p.pid,'adopted_live':True}}));raise SystemExit(0)
 except psutil.NoSuchProcess:pass
with (r/'supervisor.log').open('a') as output:
 p=subprocess.Popen({command!r},cwd=root,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
pidfile.write_text(str(p.pid)+chr(10));print(json.dumps({{'pid':p.pid}}))
'''
    result = json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))
    with (run / 'watcher.log').open('a') as output:
        watcher = subprocess.Popen([str(ROOT / '.venv-eval/bin/python'), '-u',
            str(ROOT / 'scripts/watch_hardening_branch.py'), '--branch', 'adversarial_dpo_v1', '--gpu', '2'],
            cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    publish('A100_adversarial_DPO_dispatched', remote=result, remote_run=str(destination),
        local_watcher=watcher.pid, manifest_sha256=digest(run / 'data_manifest.json'))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / 'outputs/security_hardening_20261109_v1/adversarial_dpo_v1/dispatch_status.json',
            {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise
