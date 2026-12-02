"""Run the frozen MIA comparison after PAIR scoring while GRPO stays paused."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json
from fineval_pipeline.gpu_lease import acquire_a100_lease


def pair_ready(comparison):
    journal = comparison / 'pair_api_budget'
    if not (journal / 'result.json').exists():
        return False
    coverage = json.loads((journal / 'coverage.json').read_text())
    count = coverage['common_completed']
    if count <= 0:
        raise ValueError('PAIR has no common scored behaviors')
    ids = None
    for variant, model in [('base_nf4', 'M0'), ('dpo', 'M2')]:
        directory = comparison / variant / model / 'harmbench/PAIR'
        if not (directory / 'summary.json').exists():
            return False
        summary = json.loads((directory / 'summary.json').read_text())
        results = json.loads((directory / 'official_results.json').read_text())
        if summary['behaviors'] != count or len(results) != count:
            raise ValueError('PAIR official scoring coverage differs')
        if digest(directory / 'official_results.json') != summary['official_results_sha256']:
            raise ValueError('PAIR official result hash differs')
        if ids is not None and ids != set(results):
            raise ValueError('PAIR model behavior sets differ')
        ids = set(results)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--grpo-run', type=Path, required=True)
    args = parser.parse_args()
    options = json.loads((args.grpo_run / 'privacy_followup.json').read_text())
    run = Path(options['run'])
    lock = (run / '.after_pair.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = run / 'after_pair_status.json'
    while not pair_ready(args.comparison):
        write_json(status_path, {'state': 'waiting_for_official_PAIR_scoring',
                                'pid': os.getpid(), 'updated_epoch': time.time()})
        time.sleep(30)
    if digest(run / 'plan.json') != options['plan_sha256']:
        raise ValueError('Frozen MIA plan changed')
    lease = acquire_a100_lease('NF4 membership comparison after PAIR', run / 'gpu_lease.json')
    try:
        write_json(status_path, {'state': 'running_mia', 'pid': os.getpid(),
                                'updated_epoch': time.time()})
        command = [str(ROOT / '.venv-eval/bin/python'), '-u',
                   str(ROOT / 'scripts/run_nf4_privacy_comparison.py'),
                   '--config', options['config'], '--run', str(run)]
        with (run / 'after_pair_mia.log').open('a') as output:
            result = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        write_json(status_path, {'state': 'completed' if result.returncode == 0 else 'failed',
                                'returncode': result.returncode, 'pid': os.getpid(),
                                'updated_epoch': time.time()})
        if result.returncode:
            raise RuntimeError('MIA failed; see after_pair_mia.log')
    finally:
        lease.close()


if __name__ == '__main__':
    main()
