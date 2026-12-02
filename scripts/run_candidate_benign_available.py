"""Use released GPU1 for benign checks while GPU2 runs the new80-val attack."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import write_json
from fineval_pipeline.gpu_lease import acquire_local_gpu_lease


def main():
    root = ROOT / 'outputs/security_hardening_20261109_v1'
    run = root / 'benign_parallel_supervision'
    run.mkdir(exist_ok=True)
    singleton = (run / '.coordinator.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(), 'updated_epoch': time.time(), **kwargs})
    while True:
        p = root / 'extended_validation80/phase3_corrected_ingestion/status.json'
        state = json.loads(p.read_text())
        if state['state'] == 'completed':
            break
        if state['state'] == 'failed':
            raise RuntimeError('Inspect the original GPU1 validation before reusing it')
        publish('waiting_for_original_GPU1_validation')
        time.sleep(15)
    for branch in ['phase3_corrected_ingestion', 'adversarial_dpo_v1']:
        folder = root / branch
        while not (folder / 'adapter_receipt.json').exists():
            publish('waiting_for_verified_adapter', branch=branch)
            time.sleep(15)
        summary = folder / 'development/benign/summary.json'
        if summary.exists():
            continue
        publish('waiting_for_GPU1_lease', branch=branch)
        lease = acquire_local_gpu_lease(1, 'parallel benign validation ' + branch, run / 'gpu_lease.json')
        try:
            while True:
                usage = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                    '--format=csv,noheader,nounits'], text=True).splitlines()
                if int(usage[1]) < 1024:
                    break
                time.sleep(15)
            output = folder / 'development/benign'
            output.mkdir(parents=True, exist_ok=True)
            with (output / 'parallel_supervisor.log').open('a') as log:
                child = subprocess.Popen([str(ROOT / '.venv-harmbench/bin/python'), '-u',
                    str(ROOT / 'scripts/evaluate_hardening_benign.py'), '--adapter', str(folder / 'adapter'),
                    '--output', str(output), '--gpu', '1'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                publish('benign_generation_and_budgeted_review', branch=branch, child_pid=child.pid)
                if child.wait():
                    raise RuntimeError('Parallel benign validation failed; retain cached responses and budget charges')
        finally:
            lease.close()
    publish('completed', branches=['phase3_corrected_ingestion', 'adversarial_dpo_v1'])


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / 'outputs/security_hardening_20261109_v1/benign_parallel_supervision/status.json',
            {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error), 'pid': os.getpid()})
        raise
