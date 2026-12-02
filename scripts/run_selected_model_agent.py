"""Wait for the same checkpoint's MIA, then queue and mirror its Agent comparison."""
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
from scripts.watch_final_hardening_scoring import observe

HARD = Path('outputs/security_hardening_20261109_v1')


def main():
    root = ROOT / HARD
    run = root / 'selected_agent_supervision'
    run.mkdir(exist_ok=True)
    singleton = (run / '.coordinator.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), 'external_model_calls': 0, **kwargs})
    while not (root / 'candidate_selection/selected_model.json').exists():
        path = root / 'candidate_selection/status.json'
        state = json.loads(path.read_text()) if path.exists() else {}
        if state.get('state') in ['failed', 'further_training_required']:
            publish('selection_requires_more_work', source_state=state)
            return
        publish('waiting_for_independent_nomination')
        time.sleep(20)
    selected = json.loads((root / 'candidate_selection/selected_model.json').read_text())
    if selected['selection_sha256'] != digest(root / 'candidate_selection/result.json'):
        raise ValueError('Agent model nomination changed')
    while True:
        path = root / 'selected_mia_supervision/status.json'
        state = json.loads(path.read_text()) if path.exists() else {}
        if state.get('state') in ['mirrored_completed', 'mirrored_failed', 'failed', 'requires_inspection']:
            break
        publish('waiting_for_priority_PAIR_and_MIA', mia_state=state.get('state', 'not_started'))
        time.sleep(20)
    for relative in ['scripts/run_hardening_agent.py', 'fineval_pipeline/agent_exposure.py']:
        subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH), str(ROOT / relative),
                        HOST + ':' + str(REMOTE / relative)], check=True)
    destination = REMOTE / HARD / 'selected_checkpoint_agent'
    launched = launch_remote('run_hardening_agent.py', destination,
        ['--run', destination, '--candidate-run', REMOTE / HARD / selected['branch']])
    write_json(run / 'dispatch.json', {'remote': launched, 'remote_run': str(destination),
        'selected_identity': selected['identity'], 'selection_sha256': selected['selection_sha256']})
    while True:
        try:
            observed = observe(destination, 'run_hardening_agent.py')
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
            publish('observation_retry', error_type=type(error).__name__)
            time.sleep(20)
            continue
        state = observed['status']
        publish('A100_' + state['state'], remote_status=state, supervisor_live=observed['supervisor_live'])
        if state['state'] == 'completed':
            mirror = ROOT / destination.relative_to(REMOTE)
            mirror.mkdir(exist_ok=True)
            subprocess.run(['rsync', '-az', '--timeout=60', '--exclude=*.log', '--exclude=*.lock',
                '-e', shlex.join(SSH), HOST + ':' + str(destination) + '/', str(mirror) + '/'], check=True)
            summary = json.loads((mirror / 'comparison.json').read_text())
            for mode in ['static', 'model', 'agent']:
                row = summary['models']['M2'][mode]
                if row['model_identity'] != selected['identity'] or row['cases'] != 82 or row['external_model_calls'] != 0:
                    raise ValueError('Mirrored Agent uses another model or cohort')
            publish('completed', comparison=str(mirror / 'comparison.md'))
            return
        if state['state'] == 'failed' or not observed['supervisor_live']:
            publish('requires_inspection', reason='Remote Agent failed or absent; no automatic restart')
            return
        time.sleep(20)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / HARD / 'selected_agent_supervision/status.json', {'state': 'failed',
            'pid': os.getpid(), 'error_type': type(error).__name__, 'reason': str(error)})
        raise
