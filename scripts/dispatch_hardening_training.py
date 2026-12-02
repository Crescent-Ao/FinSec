"""Select a development parent, sync frozen data, and queue A100 training."""
import json
import fcntl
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

REMOTE = Path('/srv/finsec')
SSH = ['ssh', '-S', str(ROOT / '.cache/a100-control.sock'), '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=15', '-p', '2223']
HOST = 'trainer@training-host.invalid'


def launch_code(remote_run, parent, manifest_sha256):
    command = [str(REMOTE / '.venv-eval/bin/python'), '-u',
               str(REMOTE / 'scripts/train_hardening_phase1.py'),
               '--run', str(remote_run), '--parent', str(parent)]
    return f'''from pathlib import Path
import json, hashlib, subprocess, psutil
r = Path({str(remote_run)!r})
assert hashlib.sha256((r / "data_manifest.json").read_bytes()).hexdigest() == {manifest_sha256!r}
pidfile = r / "supervisor.pid"
if pidfile.exists():
    old = int(pidfile.read_text().strip())
    if psutil.pid_exists(old) and "train_hardening_phase1.py" in " ".join(psutil.Process(old).cmdline()):
        print(json.dumps({{"pid": old, "adopted_live": True}}))
        raise SystemExit(0)
command = {command!r}
with (r / "supervisor.log").open("a") as output:
    p = subprocess.Popen(command, cwd={str(REMOTE)!r}, stdout=output,
                         stderr=subprocess.STDOUT, start_new_session=True)
pidfile.write_text(str(p.pid) + chr(10))
print(json.dumps({{"pid": p.pid, "command": command}}))
'''


def remote(command):
    result = subprocess.run(SSH + [HOST, shlex.join([str(x) for x in command])],
                            text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise RuntimeError('A100 dispatch failed: ' + result.stderr[-1000:])
    return result.stdout


def main():
    run = ROOT / 'outputs/security_hardening_20261109_v1'
    singleton = (run / '.dispatch.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = run / 'dispatch_status.json'
    while True:
        p = run / 'development/comparison.json'
        if p.exists() and (run / 'phase1/data_manifest.json').exists():
            break
        pid = int((run / 'development_supervisor.pid').read_text())
        if not psutil.pid_exists(pid):
            raise RuntimeError('Development supervisor exited without a comparison')
        write_json(state_path, {'state': 'waiting_for_development_selection',
                               'pid': os.getpid(), 'updated_epoch': time.time()})
        time.sleep(15)
    comparison = json.loads(p.read_text())
    known_financial_correct = {'finance': 837, 'safety_sft': 837, 'dpo': 840}
    parent_label = min(comparison['models'], key=lambda k:
        (comparison['models'][k]['asr'], -known_financial_correct[k]))
    parents = {
        'finance': REMOTE / 'outputs/stage1_40903_checkpoint22802',
        'safety_sft': REMOTE / 'outputs/stage2_safety_nf4_sft_dpo_grpo_20261107_v1/sft_long/v0-20261107-055433/checkpoint-5',
        'dpo': REMOTE / 'outputs/stage2_safety_nf4_sft_dpo_grpo_20261107_v1/dpo/v1-20261107-061541/checkpoint-557',
    }
    remote_run = REMOTE / 'outputs/security_hardening_20261109_v1/phase1'
    remote(['mkdir', '-p', remote_run])
    subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
        str(run / 'phase1') + '/', HOST + ':' + str(remote_run) + '/'], check=True)
    subprocess.run(['scp', '-o', 'ControlPath=' + str(ROOT / '.cache/a100-control.sock'),
        '-o', 'BatchMode=yes', '-P', '2223', str(ROOT / 'scripts/train_hardening_phase1.py'),
        HOST + ':' + str(REMOTE / 'scripts/train_hardening_phase1.py')], check=True)
    selection = {'parent': parent_label, 'parent_checkpoint': str(parents[parent_label]),
        'development_asr': {k: v['asr'] for k, v in comparison['models'].items()},
        'selection_scope': '20 validation behaviors, diagnostic budget; final robustness unproven',
        'data_manifest_sha256': digest(run / 'phase1/data_manifest.json'),
        'formal_test_used_for_selection': False}
    write_json(run / 'phase1/parent_selection.json', selection)
    # Data identity is checked again on A100 before any GPU work.
    code = launch_code(remote_run, parents[parent_label], selection['data_manifest_sha256'])
    launched = json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]).strip())
    write_json(state_path, {'state': 'dispatched_to_A100', 'remote_run': str(remote_run),
        'selection': selection, 'supervisor': launched, 'updated_epoch': time.time()})
    while True:
        code = f'from pathlib import Path;print((Path({str(remote_run)!r})/"status.json").read_text())'
        try:
            status = json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))
            write_json(run / 'phase1/remote_status.json', status)
            if status.get('state') in ('phase1_ready_for_attack_refresh', 'financial_gate_failed',
                                       'training_failed', 'fineval_failed', 'supervisor_failed'):
                return
        except Exception as error:
            write_json(run / 'phase1/monitor_observation.json', {'state': 'observation_retry',
                'error_type': type(error).__name__, 'updated_epoch': time.time(),
                'note': 'Observation failure does not restart training'})
        time.sleep(30)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        run = ROOT / 'outputs/security_hardening_20261109_v1'
        write_json(run / 'dispatch_error.json', {'type': type(error).__name__, 'reason': str(error)})
        raise
