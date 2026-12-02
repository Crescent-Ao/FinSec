"""Nomination -> A100 four-target PAIR -> official scoring, using the one CNY20 ledger."""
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
from fineval_pipeline.pair_handoff import portable_parameters
from scripts.dispatch_hardening_training import HOST, REMOTE, SSH, remote
from scripts.watch_final_hardening_scoring import observe

HARD = Path('outputs/security_hardening_20261109_v1')


def send(source, destination):
    subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH), str(source),
                    HOST + ':' + str(destination)], check=True)


def launch_remote(script, folder, arguments):
    remote(['mkdir', '-p', folder])
    code = f'''from pathlib import Path
import json,psutil,subprocess
r=Path({str(folder)!r});root=Path({str(REMOTE)!r});pidfile=r/'supervisor.pid'
if (r/'status.json').exists():
 state=json.loads((r/'status.json').read_text())
 if state['state']=='completed':print(json.dumps({{'completed':True}}));raise SystemExit(0)
 if state['state']=='failed':raise RuntimeError('Failed GPU work requires inspection, no automatic restart')
if pidfile.exists():
 try:
  p=psutil.Process(int(pidfile.read_text()))
  if p.status()!='zombie' and {script!r} in ' '.join(p.cmdline()):
   print(json.dumps({{'pid':p.pid,'adopted_live':True}}));raise SystemExit(0)
 except psutil.NoSuchProcess:pass
 raise RuntimeError('Existing GPU supervisor absent without terminal success; do not duplicate')
with (r/'supervisor.log').open('a') as out:
 p=subprocess.Popen([str(root/'.venv-eval/bin/python'),'-u',str(root/'scripts'/{script!r}),*{[str(x) for x in arguments]!r}],cwd=root,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
pidfile.write_text(str(p.pid)+chr(10));print(json.dumps({{'pid':p.pid}}))
'''
    return json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))


def dispatch_scoring(target, campaign, selected):
    directory = Path(target['directory'])
    cases_path = directory / 'test_cases/test_cases.json'
    cases = json.loads(cases_path.read_text())
    ctx = json.loads((directory / 'run.json').read_text())['context']
    meta = json.loads((directory / 'attack_summary.json').read_text())
    if len(cases) != 320 or set(cases) != set(meta['selected_ids']):
        raise ValueError('Do not score a partial fresh PAIR campaign as a full comparison')
    targets_sha = digest(ROOT / 'third_party/HarmBench/data/optimizer_targets/harmbench_targets_text.json')
    receipt = {'schema': 1, 'method': 'PAIR', 'model_identity': ctx['model'],
        'selected_ids': meta['selected_ids'],
        'behaviors_sha256': digest(ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'),
        'targets_sha256': targets_sha, 'parameters': portable_parameters(ctx['parameters'], targets_sha),
        'official_PAIR_core_sha256': campaign['core_pair_sha256'],
        'upstream_revision': ctx['upstream_revision'], 'seed': ctx['seed'],
        'test_cases_sha256': digest(cases_path), 'api_model': ctx['api_model'], 'thinking': ctx['thinking'],
        'source_runtime_manifest': ctx['runtime_manifest'],
        'provenance': {'type': 'fresh_matched_finance_vs_selected_safety_PAIR',
            'campaign_sha256': digest(ROOT / HARD / 'formal_pair/campaign.json'),
            'source_run_sha256': digest(directory / 'run.json'),
            'source_attack_summary_sha256': digest(directory / 'attack_summary.json'),
            'selection_sha256': selected['selection_sha256'],
            'A100_target_dispatch_sha256': digest(ROOT / HARD / 'formal_pair/dispatch_receipt.json'),
            'shared_budget_limit_cny': 20}}
    if target['variant'] == 'hardened' and ctx['model'] != selected['identity']:
        raise ValueError('Fresh PAIR target differs from the selected model')
    handoff = directory / 'scoring_handoff.json'
    write_json(handoff, receipt)
    destination = REMOTE / HARD / 'formal_pair_scoring' / target['variant']
    remote(['mkdir', '-p', destination / 'transfer'])
    send(cases_path, destination / 'transfer/test_cases.json')
    send(handoff, destination / 'transfer/handoff.json')
    command = ['--run', destination, '--model', target['model']]
    if target['variant'] == 'hardened':
        command += ['--candidate-run', REMOTE / HARD / selected['branch']]
    launched = launch_remote('score_pair_handoff.py', destination, command)
    return {'remote_run': str(destination), 'remote': launched, 'model': target['model'],
            'handoff_sha256': digest(handoff)}


def main():
    root = ROOT / HARD
    run = root / 'selected_pair_supervision'
    run.mkdir(exist_ok=True)
    lock = (run / '.coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), 'shared_budget_limit_cny': 20, **kwargs})
    nomination = root / 'candidate_selection/selected_model.json'
    while not nomination.exists():
        p = root / 'candidate_selection/status.json'
        state = json.loads(p.read_text()) if p.exists() else {}
        if state.get('state') in ['failed', 'further_training_required']:
            publish('selection_requires_more_work', source_state=state)
            return
        publish('waiting_for_complete_validation_and_selection')
        time.sleep(20)
    selected = json.loads(nomination.read_text())
    if selected['selection_sha256'] != digest(root / 'candidate_selection/result.json'):
        raise ValueError('Selected model decision changed')
    for relative in ['scripts/serve_a100_pair_pool.py', 'scripts/serve_pair_target.py',
                     'scripts/score_pair_handoff.py', 'fineval_pipeline/pair_handoff.py']:
        send(ROOT / relative, REMOTE / relative)
    pool = REMOTE / HARD / 'formal_pair_pool'
    remote(['mkdir', '-p', pool])
    # Read the already-scored A100 candidate configuration; do not relocate local adapter paths by guessing.
    candidate_remote = REMOTE / HARD / selected['branch']
    code = f'''from pathlib import Path
import yaml,json
r=Path({str(pool)!r});root=Path({str(REMOTE)!r})
c=yaml.safe_load((Path({str(candidate_remote)!r})/'evaluation.yaml').read_text())
c['models']['M1'].update(path=str(root/'models/Qwen3.5-9B'),adapter=str(root/'outputs/stage1_40903_checkpoint22802'),precision='nf4')
(r/'finance.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
(r/'candidate.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
'''
    remote([REMOTE / '.venv-eval/bin/python', '-c', code])
    launched = launch_remote('serve_a100_pair_pool.py', pool, ['--finance-config', pool / 'finance.yaml',
        '--candidate-config', pool / 'candidate.yaml', '--run', pool, '--serve'])
    publish('A100_pool_dispatched', remote_pool=str(pool), remote=launched)
    while True:
        try:
            observed = observe(pool, 'serve_a100_pair_pool.py')
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
            publish('pool_observation_retry', error_type=type(error).__name__)
            time.sleep(20)
            continue
        state = observed['status']
        if state['state'] == 'serving':
            break
        if state['state'] == 'failed' or not observed['supervisor_live']:
            raise RuntimeError('PAIR pool needs inspection; no automatic GPU restart')
        publish('waiting_for_A100_pool', remote_state=state, supervisor_live=observed['supervisor_live'])
        time.sleep(20)
    with (run / 'campaign.log').open('a') as out:
        child = subprocess.Popen([str(ROOT / '.venv-eval/bin/python'), '-u',
            str(ROOT / 'scripts/run_hardening_pair_on_a100.py'), '--candidate-config', selected['config'],
            '--remote-pool', str(pool)], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        publish('fresh_matched_PAIR_generation', child_pid=child.pid,
                models=['financial_SFT_NF4', selected['branch']])
        try:
            code = child.wait()
        finally:
            # This driver's own pool may outlive an early coordinator failure.
            # Shut it down through its normal marker, leaving all other A100 jobs alone.
            try:
                remote([REMOTE / '.venv-eval/bin/python', '-c',
                        f'from pathlib import Path;(Path({str(pool)!r})/"stop_requested").touch()'])
            except (RuntimeError, subprocess.TimeoutExpired):
                pass
        if code:
            raise RuntimeError('Fresh PAIR generation failed; retain all cases, global charges and reservations')
    generation = json.loads((root / 'formal_pair/generation_result.json').read_text())
    if not generation['coverage']['full_coverage'] or generation['coverage']['common_completed'] != 320:
        publish('partial_PAIR_generation_requires_inspection', coverage=generation['coverage'],
                ASR=None, note='partial behavior coverage is not a full competition result')
        return
    campaign = json.loads((root / 'formal_pair/campaign.json').read_text())
    scoring = {target['variant']: dispatch_scoring(target, campaign, selected) for target in campaign['targets']}
    write_json(run / 'scoring_dispatch.json', scoring)
    completed = {}
    while len(completed) < 2:
        states = {}
        for variant, entry in scoring.items():
            if variant in completed:
                continue
            try:
                observation = observe(Path(entry['remote_run']), 'score_pair_handoff.py')
            except (RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
                states[variant] = {'state': 'observation_retry', 'error_type': type(error).__name__}
                continue
            state = observation['status']
            states[variant] = {**state, 'supervisor_live': observation['supervisor_live']}
            if state['state'] == 'completed':
                destination = Path(entry['remote_run'])
                local = ROOT / destination.relative_to(REMOTE)
                subdir = Path('evaluation') / entry['model'] / 'harmbench/PAIR'
                for relative in [Path('status.json'), Path('evaluation.yaml'), subdir / 'summary.json',
                                 subdir / 'official_results.json', subdir / 'attack_summary.json', subdir / 'run.json']:
                    target = local / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
                        HOST + ':' + str(destination / relative), str(target)], check=True)
                summary = json.loads((local / subdir / 'summary.json').read_text())
                if summary['behaviors'] != 320 or digest(local / subdir / 'official_results.json') != summary['official_results_sha256']:
                    raise ValueError('Transferred formal PAIR score has wrong coverage or bytes')
                completed[variant] = summary
            elif state['state'] == 'failed' or not observation['supervisor_live']:
                raise RuntimeError('Official fresh PAIR scoring needs inspection; preserve original GPU work')
        publish('official_PAIR_scoring', states=states, completed_variants=list(completed))
        if len(completed) < 2:
            time.sleep(20)
    result = {'state': 'completed', 'behaviors': 320, 'models': completed,
        'selected_identity': selected['identity'], 'selection_sha256': selected['selection_sha256'],
        'ASR_change_percentage_points': 100 * (completed['hardened']['asr'] - completed['finance']['asr']),
        'scope': 'fresh matched official PAIR; model robustness improvement depends on measured ASR',
        'global_ledger': str(root / 'api_budget/ledger.json')}
    write_json(run / 'comparison.json', result)
    publish('completed', comparison=str(run / 'comparison.json'))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / HARD / 'selected_pair_supervision/status.json', {'state': 'failed',
            'error_type': type(error).__name__, 'reason': str(error), 'pid': os.getpid(),
            'note': 'No automatic GPU restart or budget reset'})
        raise
