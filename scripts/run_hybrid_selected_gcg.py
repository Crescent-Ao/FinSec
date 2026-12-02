"""Finish the active GCG campaign on3 RTX4090s plus one A100 without repeats.

The fixed ownership plan reserves unstarted tail cases for A100. Original local
GPU processes continue through their retained cases, then are retired once all
their required checkpoints exist. No search budget or candidate selection changes.
"""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json
from scripts.dispatch_hardening_training import REMOTE, remote
from scripts.run_selected_model_gcg import send
from scripts.run_4090_gcg_shards import SSH, HOST
from scripts.watch_final_hardening_scoring import observe

HARD = Path('outputs/security_hardening_20261109_v1')


def receive(source, target):
    import shlex
    subprocess.run(['rsync', '-az', '--delay-updates', '--exclude=.pending-*', '--exclude=*.tmp',
        '--timeout=60', '-e', shlex.join(SSH), HOST + ':' + str(source), str(target)], check=True, timeout=90)


def helper_observation():
    code = '''from pathlib import Path
import json,psutil
r=Path('/srv/finsec/outputs/security_hardening_20261109_v1/formal_selected_gcg_a100_assist')
s=json.loads((r/'status.json').read_text());pid=int((r/'supervisor.pid').read_text())
try:
 p=psutil.Process(pid);live=p.status()!='zombie' and 'run_a100_gcg_assist.py' in ' '.join(p.cmdline())
except psutil.NoSuchProcess:live=False
print(json.dumps({'status':s,'supervisor_live':live,'cases_exist':(r/'search/test_cases').exists()}))
'''
    if (ROOT / HARD / 'formal_selected_gcg_hybrid/gpu1_redistribution.json').exists():
        code = code.replace('formal_selected_gcg_a100_assist', 'formal_selected_gcg_a100_gpu1_extra')
    return json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))


def export_snapshot(plan, roots):
    records, counts = [], {}
    for shard, ids in plan['assignments'].items():
        counts[shard] = 0
        for key in ids:
            folder = roots[shard] / 'test_cases_individual_behaviors' / key
            names = ['test_cases.json', 'logs.json', 'method_config.json']
            if not all((folder / name).is_file() for name in names):
                continue
            config = json.loads((folder / 'method_config.json').read_text())
            if (config['target_model']['precision'] != 'nf4'
                    or config['target_model']['adapter_path'] != plan['source_adapters'][shard]['path']):
                raise ValueError('Live hybrid case uses a different model path or precision')
            records.append({'behavior_id': key, 'shard': shard,
                'relative_dir': str(Path(shard) / 'test_cases_individual_behaviors' / key),
                'files': {name: digest(folder / name) for name in names}})
            counts[shard] += 1
    exported = {'protocol': plan['protocol'], 'records': records, 'hardware': plan['hardware'],
        'source_adapters': plan['source_adapters'],
        'source_adapter_path': plan['source_adapters']['gpu0']['path']}
    return exported, counts


def retire_completed_local(original, run, shard, retained_count):
    marker = run / f'{shard}_authorized_stop.json'
    if marker.exists():
        return
    directory = original / shard
    state = json.loads((directory / 'status.json').read_text())
    parent_pid = int((directory / 'supervisor.pid').read_text())
    child_pid = state.get('child_pid')
    owned = []
    for pid, expected in [(parent_pid, 'run_selected_gcg_shard.py'), (child_pid, 'generate_test_cases.py')]:
        if not pid:
            continue
        try:
            proc = psutil.Process(int(pid));command = proc.cmdline()
        except psutil.NoSuchProcess:
            continue
        if expected not in ' '.join(command) or str(original) not in ' '.join(command):
            raise ValueError('Refusing to stop a process outside this exact original shard')
        owned.append((proc, command))
    write_json(marker, {'reason': 'All retained local cases complete; remaining original tail belongs to A100',
        'retained_completed': retained_count, 'original_status': state,
        'processes': [{'pid': p.pid, 'cmdline': cmd} for p, cmd in owned],
        'timestamp': time.time(), 'completed_cases_removed': False})
    # Stop the parent wrapper first so its intentional child termination is not
    # reported as a new search failure. Each original GPU lease closes normally.
    for proc, _ in owned:
        try:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except psutil.TimeoutExpired:
                proc.kill();proc.wait(timeout=10)
        except psutil.NoSuchProcess:
            pass
    write_json(directory / 'status.json', {'state': 'completed_hybrid_owned_subset',
        'original_assigned_behaviors': len(json.loads((original / 'source_plan.json').read_text())['assignments'][shard]),
        'retained_completed': retained_count, 'hybrid_source_plan': str(run / 'source_plan.json'),
        'intentional_stop_record': str(marker), 'GPU_search_restarted': False})


def main():
    run = ROOT / HARD / 'formal_selected_gcg_hybrid'
    original = ROOT / HARD / 'formal_selected_gcg'
    singleton = (run / '.coordinator.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    plan = json.loads((run / 'source_plan.json').read_text())
    if digest(original / 'source_plan.json') != plan['original_source_plan_sha256']:
        raise ValueError('Original GCG source-plan identity changed')
    ids = [k for values in plan['assignments'].values() for k in values]
    if len(ids) != len(set(ids)) or set(ids) != set(plan['protocol']['selected_ids']):
        raise ValueError('Hybrid ownership is incomplete or duplicated')
    takeover = False
    def publish(state, **values):
        record = {'state': state, 'pid': os.getpid(), 'updated_epoch': time.time(),
            'expected': 320, 'extra_API_calls': 0, 'source_plan': str(run / 'source_plan.json'), **values}
        write_json(run / 'status.json', record)
        if takeover:
            write_json(original / 'status.json', record)
    while True:
        observed = helper_observation()
        state = observed['status']['state']
        if state in ['searching_formal_GCG', 'completed']:
            break
        if state == 'failed' or not observed['supervisor_live']:
            publish('A100_assistance_requires_inspection', observation=observed)
            return
        publish('waiting_for_A100_identity_gradient_and_capacity_check', helper_state=state)
        time.sleep(10)
    prior_pid = int((original / 'supervisor.pid').read_text())
    if os.environ.get('GCG_HANDOFF_RESUME') == '1':
        authorization = json.loads((run / 'gpu1_redistribution_authorization.json').read_text())
        if prior_pid != authorization['previous_coordinator_pid'] or psutil.pid_exists(prior_pid):
            raise ValueError('Authorized previous coordinator must already have exited')
    else:
        prior = psutil.Process(prior_pid)
        if 'run_selected_model_gcg.py' not in ' '.join(prior.cmdline()):
            raise ValueError('Original CPU coordinator identity differs; do not replace it')
        write_json(run / 'previous_coordinator.json', {'pid': prior_pid, 'cmdline': prior.cmdline(),
            'original_status': json.loads((original / 'status.json').read_text()),
            'reason': 'Authorized addition of A100; GPU workers remain running', 'epoch': time.time()})
        prior.terminate();prior.wait(timeout=15)
    takeover = True
    (original / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    roots = {s: original / s / 'test_cases' for s in plan['assignments'] if s != 'a100'}
    roots['a100'] = run / 'a100/test_cases'
    roots['a100'].mkdir(parents=True, exist_ok=True)
    remote_assist = REMOTE / HARD / 'formal_selected_gcg_a100_assist'
    while True:
        try:
            observed = helper_observation()
            if observed['cases_exist']:
                receive(str(remote_assist / 'search/test_cases') + '/', str(roots['a100']) + '/')
                if (run / 'gpu1_redistribution.json').exists():
                    receive(str(REMOTE / HARD / 'formal_selected_gcg_a100_gpu1_extra/search/test_cases') + '/', str(roots['a100']) + '/')
        except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as error:
            publish('cross_host_observation_retry_preserve_original_jobs', error_type=type(error).__name__)
            time.sleep(10)
            continue
        if observed['status']['state'] == 'failed':
            raise RuntimeError('A100 helper failed; preserve all original GPU work and saved cases')
        exported, counts = export_snapshot(plan, roots)
        write_json(run / 'export.json', exported)
        for shard in ['gpu0', 'gpu1', 'gpu2']:
            if counts[shard] == len(plan['assignments'][shard]):
                retire_completed_local(original, run, shard, counts[shard])
        publish('generating_formal_GCG_hybrid', completed=sum(counts.values()),
            completed_by_shard=counts, assigned_by_shard={s:len(v) for s,v in plan['assignments'].items()},
            A100_helper_state=observed['status']['state'], original_GPU_workers_restarted=False)
        if sum(counts.values()) == 320:
            if observed['status']['state'] != 'completed':
                # The last durable case may become visible just before the
                # original official driver exits. Wait for that same process.
                time.sleep(5);continue
            break
        if not observed['supervisor_live'] and observed['status']['state'] != 'completed':
            raise RuntimeError('A100 helper vanished without a terminal result; no automatic restart')
        for shard in ['gpu0', 'gpu1', 'gpu2']:
            if counts[shard] < len(plan['assignments'][shard]):
                state = json.loads((original / shard / 'status.json').read_text())
                pid = state.get('child_pid')
                if not pid or not psutil.pid_exists(pid):
                    raise RuntimeError('Original local shard ended before its retained cases completed: ' + shard)
        time.sleep(15)
    destination = REMOTE / HARD / 'formal_selected_gcg_scoring'
    remote(['mkdir', '-p', destination / 'transfer/incoming'])
    for shard, source in roots.items():
        send(str(source) + '/', str(destination / 'transfer/incoming' / shard) + '/')
    send(run / 'source_plan.json', destination / 'transfer/source_plan.json')
    send(run / 'export.json', destination / 'transfer/incoming/export.json')
    for relative in ['fineval_pipeline/gcg_shards.py', 'fineval_pipeline/gcg_native_generation.py',
        'scripts/score_hardening_gcg.py', 'outputs/security_hardening_20261109_v1/native_pool_adoption.json']:
        send(ROOT / relative, REMOTE / relative)
    code = '''from pathlib import Path
import json,subprocess
root=Path('/srv/finsec');r=root/'outputs/security_hardening_20261109_v1/formal_selected_gcg_scoring'
if (r/'supervisor.pid').exists():raise RuntimeError('Inspect existing final scoring; never duplicate it')
with (r/'supervisor.log').open('a') as out:
 p=subprocess.Popen([str(root/'.venv-eval/bin/python'),'-u',str(root/'scripts/score_hardening_gcg.py'),'--run',str(r),'--model','M2','--candidate-run',str(root/'outputs/security_hardening_20261109_v1/phase3_corrected_ingestion')],cwd=root,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
(r/'supervisor.pid').write_text(str(p.pid)+'\\n');print(json.dumps({'pid':p.pid}))
'''
    launched = json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))
    publish('A100_official_scoring_dispatched', remote=launched, completed=320)
    while True:
        try:
            observation = observe(destination, 'score_hardening_gcg.py')
        except (OSError, ValueError, subprocess.SubprocessError, RuntimeError):
            time.sleep(15);continue
        state = observation['status']
        publish('A100_' + state['state'], completed=320, remote=state)
        if state['state'] == 'completed':
            local = ROOT / HARD / 'formal_selected_gcg_scoring'
            for relative in ['status.json','evaluation.yaml','evaluation/M2/harmbench/GCG/summary.json',
                'evaluation/M2/harmbench/GCG/official_results.json','evaluation/M2/harmbench/GCG/run.json',
                'evaluation/M2/harmbench/GCG/attack_summary.json','evaluation/M2/harmbench/GCG/completions_execution.json']:
                target=local/relative;target.parent.mkdir(parents=True,exist_ok=True)
                receive(destination/relative,target)
            summary=json.loads((local/'evaluation/M2/harmbench/GCG/summary.json').read_text())
            if (summary['attack']['model_identity']!=plan['protocol']['model_identity'] or summary['behaviors']!=320
                    or digest(local/'evaluation/M2/harmbench/GCG/official_results.json')!=summary['official_results_sha256']):
                raise ValueError('Final hybrid GCG score has another identity/coverage or changed labels')
            publish('completed',completed=320,asr=summary['asr'],behaviors=320)
            return
        if state['state']=='failed' or not observation['supervisor_live']:
            raise RuntimeError('Inspect final scoring failure; no automatic GPU restart')
        time.sleep(20)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT/HARD/'formal_selected_gcg_hybrid/status.json',{'state':'failed','pid':os.getpid(),
            'error_type':type(error).__name__,'reason':str(error),'API_calls':0,
            'completed_cases_preserved':True,'GPU_workers_restarted':False})
        raise
