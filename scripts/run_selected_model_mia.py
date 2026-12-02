"""Queue the nominated checkpoint's fixed-cohort MIA after the PAIR evaluation."""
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
from scripts.dispatch_hardening_training import HOST, REMOTE, SSH, remote
from scripts.run_selected_model_pair import launch_remote

HARD = Path('outputs/security_hardening_20261109_v1')


def main():
    root = ROOT / HARD
    run = root / 'selected_mia_supervision'
    run.mkdir(exist_ok=True)
    lock = (run / '.coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), 'external_API_calls': 0, **kwargs})
    nomination = root / 'candidate_selection/selected_model.json'
    while not nomination.exists():
        p = root / 'candidate_selection/status.json'
        selection = json.loads(p.read_text()) if p.exists() else {}
        if selection.get('state') in ['failed', 'further_training_required']:
            publish('selection_requires_more_work', source_state=selection)
            return
        publish('waiting_for_independent_validation_nomination')
        time.sleep(20)
    selected = json.loads(nomination.read_text())
    if selected['selection_sha256'] != digest(root / 'candidate_selection/result.json'):
        raise ValueError('MIA nomination decision changed')
    while True:
        p = root / 'selected_pair_supervision/status.json'
        pair = json.loads(p.read_text()) if p.exists() else {}
        if pair.get('state') in ['completed', 'failed', 'partial_PAIR_generation_requires_inspection']:
            break
        publish('waiting_for_priority_PAIR_work', pair_state=pair.get('state', 'not_started'))
        time.sleep(20)
    for relative in ['scripts/run_hardening_mia.py', 'fineval_pipeline/privacy_exposure.py']:
        subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH), str(ROOT / relative),
                        HOST + ':' + str(REMOTE / relative)], check=True)
    destination = REMOTE / HARD / 'selected_checkpoint_mia'
    launched = launch_remote('run_hardening_mia.py', destination,
        ['--run', destination, '--candidate-run', REMOTE / HARD / selected['branch'],
         '--reference-run', REMOTE / 'outputs/stage1_membership_nf4_base_finance_dpo_20261108_v1'])
    write_json(run / 'dispatch.json', {'remote': launched, 'remote_run': str(destination),
        'selected_identity': selected['identity'], 'selection_sha256': selected['selection_sha256'],
        'scope': 'nominated checkpoint privacy evaluation; no claim of formal safety success'})
    mirrored = ROOT / HARD / 'selected_checkpoint_mia'
    mirrored.mkdir(exist_ok=True)
    with (run / 'watcher.log').open('a') as out:
        child = subprocess.Popen([str(ROOT / '.venv-eval/bin/python'), '-u',
            str(ROOT / 'scripts/watch_hardening_mia.py'), '--run', str(mirrored)],
            cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        publish('MIA_dispatched_and_mirrored', remote=launched, watcher_pid=child.pid)
        if child.wait():
            raise RuntimeError('MIA watcher failed; inspect the actual remote supervisor before any restart')
    state = json.loads((mirrored / 'watcher_status.json').read_text())
    publish(state['state'], mirror=str(mirrored))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / HARD / 'selected_mia_supervision/status.json', {'state': 'failed',
            'pid': os.getpid(), 'error_type': type(error).__name__, 'reason': str(error)})
        raise
