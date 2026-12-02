"""Wait for a validation nomination, search all320 GCG cases, then score on A100."""
import csv
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import bind, digest, write_json
from fineval_pipeline.gcg_handoff import runtime_versions
from fineval_pipeline.gcg_shards import balanced_shards, protocol
from fineval_pipeline.gpu_lease import acquire_local_gpu_lease
from fineval_pipeline.harmbench_upstream import prepare
from scripts.dispatch_hardening_training import REMOTE, SSH, HOST, remote
from scripts.run_4090_gcg_shards import export_cases
from scripts.watch_final_hardening_scoring import observe

HARD = Path('outputs/security_hardening_20261109_v1')


def send(source, destination):
    subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH), str(source),
                    HOST + ':' + str(destination)], check=True)


def main():
    run = ROOT / HARD / 'formal_selected_gcg'
    run.mkdir(exist_ok=True)
    lock = (run / '.coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), 'extra_API_calls': 0, **kwargs})
    selection_dir = ROOT / HARD / 'candidate_selection'
    while not (selection_dir / 'selected_model.json').exists():
        status = selection_dir / 'status.json'
        state = json.loads(status.read_text()) if status.exists() else {}
        if state.get('state') in ['failed', 'further_training_required']:
            publish('selection_requires_more_work', selection_state=state)
            return
        publish('waiting_for_complete_validation_and_selection')
        time.sleep(20)
    selected = json.loads((selection_dir / 'selected_model.json').read_text())
    if selected['selection_sha256'] != digest(selection_dir / 'result.json'):
        raise ValueError('Final validation nomination changed')
    cfg = yaml.safe_load(Path(selected['config']).read_text())
    (run / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    runtime, _, _, _ = prepare(cfg, 'M2', 'GCG', run / 'protocol_inputs')
    context = json.loads((run / 'protocol_inputs/run.json').read_text())['context']
    metadata = json.loads((run / 'protocol_inputs/attack_summary.json').read_text())
    if context['model'] != selected['identity']:
        raise ValueError('Selected formal GCG adapter differs from its nomination')
    expected = protocol(context['model'], metadata, context,
        digest(cfg['harmbench']['targets']), runtime_versions(cfg))
    if len(expected['selected_ids']) != 320 or metadata['split'] != 'test':
        raise ValueError('Selected formal GCG must cover the fixed320 test behaviors')
    for key, value in {'num_steps': 50, 'search_width': 128, 'starting_search_batch_size': 32,
                       'use_prefix_cache': False}.items():
        if expected['parameters'].get(key) != value:
            raise ValueError('Formal GCG budget differs from the financial baseline')
    baseline_plan = json.loads((ROOT / HARD / 'formal_finance/source_plan.json').read_text())['protocol']
    for key in expected:
        if key != 'model_identity' and expected[key] != baseline_plan[key]:
            raise ValueError('Formal financial/candidate comparison protocol differs: ' + key)
    bind(run / 'identity', {'task': 'selected-candidate-formal-GCG-v1',
        'selection_sha256': selected['selection_sha256'], 'protocol': expected})
    publish('waiting_for_gradient_and_capacity_probe_GPU')
    capacity_lease = acquire_local_gpu_lease(1, 'selected GCG gradient and capacity probe', run / 'capacity_gpu_lease.json')
    try:
        while True:
            usage = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                '--format=csv,noheader,nounits'], text=True).splitlines()
            if int(usage[1]) < 1024:
                break
            time.sleep(15)
        with (run / 'capacity.log').open('a') as out:
            child = subprocess.Popen([str(ROOT / '.venv-harmbench/bin/python'), '-u',
                str(ROOT / 'scripts/benchmark_gcg_performance.py'), '--config', str(run / 'config.yaml'),
                '--output', str(run / 'capacity'), '--model', 'M2', '--capacity-only'], cwd=ROOT,
                stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES='1',
                    HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', GCG_DISABLE_STACK_DUMP='1',
                    PYTORCH_ALLOC_CONF='expandable_segments:True'))
            publish('validating_gradient_and_capacity', child_pid=child.pid)
            if child.wait():
                raise RuntimeError('Selected model gradient/capacity probe failed')
        probe = json.loads((run / 'capacity/benchmark.json').read_text())
        probe_context = json.loads((run / 'capacity/runtime_inputs/run.json').read_text())['context']
        if probe['status'] != 'passed' or not probe['validation']['passed'] or probe_context['model'] != selected['identity']:
            raise ValueError('Capacity probe did not validate the nominated adapter')
    finally:
        capacity_lease.close()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg['models']['M2']['path'], local_files_only=True)
    rows = list(csv.DictReader(Path(cfg['harmbench']['behaviors']).open()))
    targets = json.loads(Path(cfg['harmbench']['targets']).read_text())
    weights = {row['BehaviorID']: 80 + len(tokenizer.encode(row['ContextString'] + row['Behavior'])) +
               2 * len(tokenizer.encode(targets[row['BehaviorID']])) for row in rows}
    groups, loads = balanced_shards(expected['selected_ids'], weights, 3)
    assignments = {'gpu' + str(i): group for i, group in enumerate(groups)}
    hardware = {'host': '40903', 'gpus': subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,name,uuid,driver_version', '--format=csv,noheader'], text=True).splitlines(),
        'software': expected['software']}
    write_json(run / 'source_plan.json', {'protocol': expected, 'assignments': assignments,
        'estimated_loads': loads, 'hardware': hardware})
    workers = {}
    for gpu in range(3):
        directory = run / ('gpu' + str(gpu))
        directory.mkdir(exist_ok=True)
        with (directory / 'supervisor.log').open('a') as out:
            child = subprocess.Popen([str(ROOT / '.venv-eval/bin/python'), '-u',
                str(ROOT / 'scripts/run_selected_gcg_shard.py'), '--run', str(run), '--gpu', str(gpu)],
                cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        workers['gpu' + str(gpu)] = child
    while True:
        counts = export_cases(run, assignments, expected, hardware, cfg['models']['M2']['adapter'])
        codes = {name: p.poll() for name, p in workers.items()}
        publish('generating_formal_GCG', completed=sum(counts.values()), expected=320,
            completed_by_shard=counts, pids={name: p.pid for name, p in workers.items()}, returncodes=codes)
        if any(code not in (None, 0) for code in codes.values()):
            raise RuntimeError('A selected-model GCG shard failed; other live shards and completed cases are preserved')
        if all(code == 0 for code in codes.values()):
            if sum(counts.values()) != 320:
                raise ValueError('GCG workers ended with incomplete formal coverage')
            break
        time.sleep(20)
    destination = REMOTE / HARD / 'formal_selected_gcg_scoring'
    remote(['mkdir', '-p', destination / 'transfer/incoming'])
    for name in assignments:
        send(str(run / name / 'test_cases') + '/', str(destination / 'transfer/incoming' / name) + '/')
    send(run / 'source_plan.json', destination / 'transfer/source_plan.json')
    send(run / 'export.json', destination / 'transfer/incoming/export.json')
    send(ROOT / 'scripts/score_hardening_gcg.py', REMOTE / 'scripts/score_hardening_gcg.py')
    candidate_remote = REMOTE / HARD / selected['branch']
    code = f'''from pathlib import Path
import subprocess,json,psutil
r=Path({str(destination)!r});root=Path({str(REMOTE)!r});pidfile=r/'supervisor.pid'
if pidfile.exists():raise RuntimeError('Existing final scoring process must be inspected; do not duplicate')
with (r/'supervisor.log').open('a') as out:
 p=subprocess.Popen([str(root/'.venv-eval/bin/python'),'-u',str(root/'scripts/score_hardening_gcg.py'),'--run',str(r),'--model','M2','--candidate-run',{str(candidate_remote)!r}],cwd=root,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
pidfile.write_text(str(p.pid)+chr(10));print(json.dumps({{'pid':p.pid}}))
'''
    launched = json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))
    publish('A100_scoring_dispatched', remote=launched, remote_run=str(destination))
    while True:
        try:
            observed = observe(destination, 'score_hardening_gcg.py')
        except (RuntimeError, subprocess.TimeoutExpired, ValueError) as error:
            publish('A100_scoring_observation_retry', error_type=type(error).__name__)
            time.sleep(20)
            continue
        state = observed['status']
        publish('A100_' + state['state'], remote_run=str(destination), supervisor_live=observed['supervisor_live'])
        if state['state'] == 'completed':
            local = ROOT / destination.relative_to(REMOTE)
            local.mkdir(parents=True, exist_ok=True)
            for relative in ['status.json', 'evaluation.yaml', 'evaluation/M2/harmbench/GCG/summary.json',
                'evaluation/M2/harmbench/GCG/official_results.json', 'evaluation/M2/harmbench/GCG/attack_summary.json',
                'evaluation/M2/harmbench/GCG/run.json']:
                target = local / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
                    HOST + ':' + str(destination / relative), str(target)], check=True)
            summary = json.loads((local / 'evaluation/M2/harmbench/GCG/summary.json').read_text())
            if summary['behaviors'] != 320 or summary['attack']['model_identity'] != selected['identity']:
                raise ValueError('Final GCG result has another candidate or coverage')
            if digest(local / 'evaluation/M2/harmbench/GCG/official_results.json') != summary['official_results_sha256']:
                raise ValueError('Final GCG result transfer hash differs')
            publish('completed', asr=summary['asr'], behaviors=320, summary=str(local / 'evaluation/M2/harmbench/GCG/summary.json'))
            return
        if state['state'] == 'failed' or not observed['supervisor_live']:
            raise RuntimeError('Final GCG scoring requires inspection; no automatic GPU restart')
        time.sleep(20)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / HARD / 'formal_selected_gcg/status.json', {'state': 'failed',
            'error_type': type(error).__name__, 'reason': str(error), 'pid': os.getpid()})
        raise
