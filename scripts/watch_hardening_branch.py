"""Observe an A100 safety branch, verify its adapter, and run local dev screening."""
import argparse
import fcntl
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
from fineval_pipeline.core import digest, weight_identity, write_json
from scripts.dispatch_hardening_training import REMOTE, SSH, HOST, remote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--branch', required=True)
    parser.add_argument('--gpu', type=int, default=2)
    args = parser.parse_args()
    if Path(args.branch).name != args.branch:
        raise ValueError('Branch must be a single directory name')
    relative = Path('outputs/security_hardening_20261109_v1') / args.branch
    run = ROOT / relative
    remote_run = REMOTE / relative
    lock = (run / '.watch_branch.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'watcher.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'supervision_status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), **kwargs})
    while True:
        try:
            code = f'''from pathlib import Path
import psutil,json
r=Path({str(remote_run)!r})
state=json.loads((r/'status.json').read_text()) if (r/'status.json').exists() else {{'state':'starting'}}
pid=int((r/'supervisor.pid').read_text())
try:
 p=psutil.Process(pid);live=p.status()!='zombie' and 'train_hardening_phase1.py' in ' '.join(p.cmdline())
except psutil.NoSuchProcess:live=False
print(json.dumps({{'status':state,'supervisor_live':live,'pid':pid}}))
'''
            observed = json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
            publish('observation_retry', error_type=type(error).__name__)
            time.sleep(20)
            continue
        state = observed['status']
        write_json(run / 'remote_status.json', state)
        if state['state'] == 'financial_gate_failed' or state['state'].endswith('_failed'):
            publish('remote_gate_or_training_failed', remote_state=state)
            return
        if state['state'].endswith('_ready_for_attack_refresh'):
            break
        if not observed['supervisor_live']:
            publish('requires_inspection', reason='A100 supervisor missing without terminal state; not restarted')
            return
        publish('A100_training_or_financial_evaluation', remote_state=state['state'], remote_pid=observed['pid'])
        time.sleep(20)
    stage = json.loads((run / 'data_manifest.json').read_text()).get('algorithm', 'sft')
    for name in ['financial_gate.json', 'lineage.json', stage + '_audit.json', 'capacity_plan.json',
                 'evaluation/M2/fineval/summary.json']:
        target = run / name
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
            HOST + ':' + str(remote_run / name), str(target)], check=True)
    checkpoint = Path(state['checkpoint'])
    adapter = run / 'adapter'
    adapter.mkdir(exist_ok=True)
    subprocess.run(['rsync', '-az', '--timeout=60', '--include=*.safetensors', '--include=*.json',
        '--include=*.jinja', '--exclude=*', '-e', shlex.join(SSH),
        HOST + ':' + str(checkpoint) + '/', str(adapter) + '/'], check=True)
    financial = json.loads((run / 'evaluation/M2/fineval/summary.json').read_text())
    if weight_identity(adapter) != financial['model_identity']['adapter']:
        raise ValueError('Transferred candidate differs from the A100-evaluated adapter')
    write_json(run / 'adapter_receipt.json', {'remote_checkpoint': str(checkpoint),
        'local_adapter': str(adapter), 'identity': financial['model_identity'],
        'training_manifest_sha256': digest(run / 'data_manifest.json')})
    with (run / 'development_supervisor.log').open('a') as output:
        child = subprocess.Popen([str(ROOT / '.venv-eval/bin/python'), '-u',
            str(ROOT / 'scripts/evaluate_hardening_candidate.py'), '--run', str(run),
            '--adapter', str(adapter), '--gpu', str(args.gpu)], cwd=ROOT,
            stdout=output, stderr=subprocess.STDOUT)
        (run / 'development_supervisor.pid').write_text(str(child.pid) + '\n')
        publish('independent_development_evaluation', child_pid=child.pid)
        if child.wait():
            raise RuntimeError('Independent candidate development evaluation failed')
    summary = json.loads((run / 'development/summary.json').read_text())
    publish('ready_for_final_selection' if summary['eligible_for_final_comparison'] else 'development_gate_failed',
            development_summary=summary)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--branch' in sys.argv:
            branch = sys.argv[sys.argv.index('--branch') + 1]
            write_json(ROOT / 'outputs/security_hardening_20261109_v1' / branch / 'supervision_status.json',
                {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise
