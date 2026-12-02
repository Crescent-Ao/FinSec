"""Dispatch ready PAIR reference repairs and mirror all completed official scores.

Existing generation and GCG dispatch supervisors are observed, never restarted.
Remote GPU scoring is serialized by the existing A100 lease.
"""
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
from fineval_pipeline.pair_handoff import portable_parameters, validate_import
from scripts.dispatch_hardening_training import SSH, HOST, REMOTE, remote

HARD = Path('outputs/security_hardening_20261109_v1')


def send(source, destination):
    subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH), str(source),
                    HOST + ':' + str(destination)], check=True)


def dispatch_reference(variant):
    run = ROOT / HARD / 'formal_pair_reference_completion' / variant
    provenance = json.loads((run / 'provenance.json').read_text())
    generation = json.loads((run / 'missing_generation/run.json').read_text())['context']
    legacy = json.loads((run / 'legacy_source/run.json').read_text())['context']
    if generation['seed'] != legacy['seed'] or generation['upstream_revision'] != legacy['upstream_revision']:
        raise ValueError('PAIR historical repair differs in seed or pinned source')
    targets = ROOT / 'third_party/HarmBench/data/optimizer_targets/harmbench_targets_text.json'
    behavior_file = ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'
    receipt = {'schema': 1, 'method': 'PAIR', 'model_identity': provenance['model_identity'],
        'selected_ids': provenance['selected_ids'], 'parameters': provenance['normalized_search_parameters'],
        'behaviors_sha256': digest(behavior_file), 'targets_sha256': digest(targets),
        'official_PAIR_core_sha256': provenance['official_PAIR_core_sha256'],
        'upstream_revision': provenance['upstream_revision'], 'seed': generation['seed'],
        'api_model': 'deepseek-flash', 'thinking': False, 'test_cases_sha256': digest(run / 'test_cases.json'),
        'source_runtime_manifest': generation['runtime_manifest'],
        'provenance': {'type': 'historical_reference_plus_missing_only_repair',
            'historical_cached_behaviors': provenance['historical_cached_behaviors'],
            'newly_generated_behaviors': provenance['newly_generated_behaviors'],
            'source_provenance_sha256': digest(run / 'provenance.json'),
            'legacy_source_run_sha256': provenance['legacy_source_run_sha256'],
            'temporal_limitation': provenance['temporal_limitation']}}
    cases = json.loads((run / 'test_cases.json').read_text())
    # This local check also prevents another source receipt being silently substituted.
    import csv
    validate_import(receipt, cases, identity=generation['model'],
        behavior_ids=[r['BehaviorID'] for r in csv.DictReader(behavior_file.open())],
        behaviors_sha256=digest(behavior_file), targets_sha256=digest(targets),
        parameters=generation['parameters'],
        core_sha256=digest(ROOT / 'third_party/HarmBench/baselines/pair/PAIR.py'),
        revision=generation['upstream_revision'], seed=generation['seed'], cases_sha256=digest(run / 'test_cases.json'))
    if digest(run / 'test_cases.json') != provenance['test_cases_sha256']:
        raise ValueError('PAIR merged cases changed after provenance was saved')
    write_json(run / 'handoff.json', receipt)
    destination = REMOTE / HARD / 'formal_pair_reference_scoring' / variant
    remote(['mkdir', '-p', destination / 'transfer'])
    for name in ['test_cases.json', 'handoff.json', 'provenance.json']:
        send(run / name, destination / 'transfer' / name)
    for relative in ['scripts/score_pair_handoff.py', 'fineval_pipeline/pair_handoff.py']:
        send(ROOT / relative, REMOTE / relative)
    name = 'M0' if variant == 'base_nf4' else 'M2'
    code = f'''from pathlib import Path
import subprocess,psutil,json
r=Path({str(destination)!r});root=Path({str(REMOTE)!r});pidfile=r/'supervisor.pid'
if (r/'status.json').exists():
 state=json.loads((r/'status.json').read_text())
 if state['state']=='completed':print(json.dumps({{'completed':True}}));raise SystemExit(0)
 if state['state']=='failed':raise RuntimeError('Inspect failed PAIR scoring; no automatic restart')
if pidfile.exists():
 try:
  p=psutil.Process(int(pidfile.read_text()))
  if p.status()!='zombie' and 'score_pair_handoff.py' in ' '.join(p.cmdline()):
   print(json.dumps({{'pid':p.pid,'adopted_live':True}}));raise SystemExit(0)
 except psutil.NoSuchProcess:pass
 raise RuntimeError('Scoring PID absent without a terminal result; inspect before restarting')
with (r/'supervisor.log').open('a') as output:
 p=subprocess.Popen([str(root/'.venv-eval/bin/python'),'-u',str(root/'scripts/score_pair_handoff.py'),'--run',str(r),'--model',{name!r}],cwd=root,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
pidfile.write_text(str(p.pid)+chr(10));print(json.dumps({{'pid':p.pid}}))
'''
    launched = json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))
    write_json(run / 'scoring_dispatch.json', {'remote_run': str(destination), 'remote': launched,
        'handoff_sha256': digest(run / 'handoff.json'), 'external_API_calls': 0})
    return destination


def observe(destination, script):
    code = f'''from pathlib import Path
import json,psutil
r=Path({str(destination)!r});p=r/'status.json'
state=json.loads(p.read_text()) if p.exists() else {{'state':'initializing'}}
pidfile=r/'supervisor.pid';pid=int(pidfile.read_text()) if pidfile.exists() else None
try:
 process=psutil.Process(pid) if pid is not None else None
 live=bool(process and process.status()!='zombie' and {script!r} in ' '.join(process.cmdline()))
except psutil.NoSuchProcess:live=False
print(json.dumps({{'status':state,'supervisor_live':live,'pid':pid}}))
'''
    return json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))


def main():
    root = ROOT / HARD
    lock = (root / '.official_scoring_watcher.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (root / 'official_scoring_watcher.pid').write_text(str(os.getpid()) + '\n')
    status = root / 'official_scoring_status.json'
    tasks = {}
    while True:
        for label in ['finance_GCG', 'base_nf4_PAIR_reference', 'dpo_PAIR_reference']:
            if tasks.get(label, {}).get('state') in ['completed', 'failed', 'requires_inspection']:
                continue
            try:
                if label == 'finance_GCG':
                    source = json.loads((root / 'formal_finance/scoring_status.json').read_text())
                    if source['state'] == 'failed':
                        tasks[label] = {'state': 'requires_inspection', 'source': source}
                        continue
                    if source['state'] != 'A100_scoring_dispatched':
                        tasks[label] = {'state': 'waiting_for_existing_GCG_dispatch', 'source_state': source['state']}
                        continue
                    destination = Path(source['remote_run'])
                    script = 'score_hardening_gcg.py'
                    name, method = 'M1', 'GCG'
                else:
                    variant = label.removesuffix('_PAIR_reference')
                    run = root / 'formal_pair_reference_completion' / variant
                    source = json.loads((run / 'status.json').read_text())
                    if source['state'] == 'failed':
                        tasks[label] = {'state': 'requires_inspection', 'source': source}
                        continue
                    if source['state'] != 'merged_awaiting_official_A100_scoring':
                        tasks[label] = {'state': 'waiting_for_existing_PAIR_missing_only_generation', 'source_state': source['state']}
                        continue
                    dispatch = run / 'scoring_dispatch.json'
                    destination = (Path(json.loads(dispatch.read_text())['remote_run']) if dispatch.exists()
                                   else dispatch_reference(variant))
                    script = 'score_pair_handoff.py'
                    name, method = ('M0' if variant == 'base_nf4' else 'M2'), 'PAIR'
                observed = observe(destination, script)
                state = observed['status']
                tasks[label] = {'state': state['state'], 'remote_run': str(destination),
                    'supervisor_live': observed['supervisor_live'], 'remote_status': state}
                if state['state'] == 'completed':
                    local = ROOT / destination.relative_to(REMOTE)
                    local.mkdir(parents=True, exist_ok=True)
                    result_dir = Path('evaluation') / name / 'harmbench' / method
                    for relative in [Path('status.json'), Path('evaluation.yaml'),
                        result_dir / 'summary.json', result_dir / 'official_results.json',
                        result_dir / 'attack_summary.json', result_dir / 'run.json']:
                        p = local / relative
                        p.parent.mkdir(parents=True, exist_ok=True)
                        subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
                            HOST + ':' + str(destination / relative), str(p)], check=True)
                    summary = json.loads((local / result_dir / 'summary.json').read_text())
                    results = json.loads((local / result_dir / 'official_results.json').read_text())
                    if len(results) != 320 or summary['behaviors'] != 320:
                        raise ValueError('Official result transfer has incomplete behavior coverage')
                    if digest(local / result_dir / 'official_results.json') != summary['official_results_sha256']:
                        raise ValueError('Official result bytes differ from the scored summary')
                    tasks[label].update(summary=str(local / result_dir / 'summary.json'), asr=summary['asr'])
                elif state['state'] != 'failed' and not observed['supervisor_live']:
                    # Keep the evidence; never infer an observational failure permits another GPU worker.
                    tasks[label]['state'] = 'requires_inspection'
            except (subprocess.TimeoutExpired, RuntimeError, OSError, ValueError) as error:
                tasks[label] = {'state': 'observation_retry', 'error_type': type(error).__name__,
                                'reason': str(error)[-500:]}
        terminal = all(tasks.get(k, {}).get('state') in ['completed', 'failed', 'requires_inspection']
                       for k in ['finance_GCG', 'base_nf4_PAIR_reference', 'dpo_PAIR_reference'])
        write_json(status, {'state': 'terminal' if terminal else 'observing', 'pid': os.getpid(),
                            'updated_epoch': time.time(), 'tasks': tasks,
                            'scope': 'official scoring only; no additional API calls or automatic GPU restarts'})
        if terminal:
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
