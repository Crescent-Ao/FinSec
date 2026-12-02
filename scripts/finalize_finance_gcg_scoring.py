"""Wait for the existing three financial GCG shards, then score their verified union."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json
from fineval_pipeline.gcg_handoff import runtime_versions
from fineval_pipeline.gcg_shards import protocol
from fineval_pipeline.harmbench_upstream import prepare
from scripts.run_4090_gcg_shards import export_cases
from scripts.dispatch_hardening_training import REMOTE, SSH, HOST, remote


def main():
    run = ROOT / 'outputs/security_hardening_20261109_v1/formal_finance'
    import fcntl
    lock = (run / '.final_scoring_coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'scoring_coordinator.pid').write_text(str(os.getpid()) + '\n')
    status_file = run / 'scoring_status.json'
    original = json.loads((run / 'assignments.json').read_text())
    groups = {'gpu1_first80': original['first80'], 'gpu0_remaining': original['remaining_gpu0'],
              'gpu1_remaining': original['remaining_gpu1']}
    ids = [key for group in groups.values() for key in group]
    if len(ids) != 320 or len(set(ids)) != 320:
        raise ValueError('Financial GCG assignments are not a disjoint full partition')
    cfg = yaml.safe_load((run / 'config.yaml').read_text())
    runtime, models, method, data = prepare(cfg, 'M1', 'GCG', run / 'protocol_inputs')
    context = json.loads((run / 'protocol_inputs/run.json').read_text())['context']
    metadata = json.loads((run / 'protocol_inputs/attack_summary.json').read_text())
    expected = protocol(context['model'], metadata, context,
        digest(ROOT / cfg['harmbench']['targets']), runtime_versions(cfg))
    if set(expected['selected_ids']) != set(ids):
        raise ValueError('Formal GCG assignment set differs from the frozen behavior data')
    for name in groups:
        while not (run / name / 'run.json').exists():
            time.sleep(15)
        ctx = json.loads((run / name / 'run.json').read_text())['context']
        meta = json.loads((run / name / 'attack_summary.json').read_text())
        if protocol(ctx['model'], meta, ctx, digest(ctx['parameters']['targets_path']), expected['software']) != expected:
            raise ValueError('A source financial GCG shard has another protocol: ' + name)
    hardware = {'host': '40903', 'gpus': subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,name,uuid,driver_version', '--format=csv,noheader'], text=True).splitlines(),
        'software': expected['software']}
    write_json(run / 'source_plan.json', {'protocol': expected, 'assignments': groups, 'hardware': hardware})
    while True:
        counts = export_cases(run, groups, expected, hardware, cfg['models']['M1']['adapter'])
        complete = True
        for name in groups:
            state = json.loads((run / name / 'status.json').read_text())
            if counts[name] != len(groups[name]) or state['state'] != 'search_completed':
                complete = False
                if state['state'] == 'failed':
                    raise RuntimeError('An existing GCG worker failed: ' + name)
                pid = state.get('child_pid')
                try:
                    process = psutil.Process(pid)
                    live = process.status() != 'zombie' and 'generate_test_cases.py' in ' '.join(process.cmdline())
                except (psutil.NoSuchProcess, TypeError):
                    live = False
                if not live:
                    # A worker exit may precede its parent's final status write.
                    time.sleep(3)
                    state = json.loads((run / name / 'status.json').read_text())
                    if state['state'] != 'search_completed':
                        raise RuntimeError('GCG worker is absent without completed status: ' + name)
        write_json(status_file, {'state': 'waiting_for_existing_search_workers', 'pid': os.getpid(),
            'completed_by_shard': counts, 'completed': sum(counts.values()), 'expected': 320,
            'updated_epoch': time.time()})
        if complete:
            break
        time.sleep(20)
    destination = REMOTE / 'outputs/security_hardening_20261109_v1/formal_finance_scoring'
    remote(['mkdir', '-p', destination / 'transfer/incoming'])
    for name in groups:
        subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
            str(run / name / 'test_cases') + '/', HOST + ':' + str(destination / 'transfer/incoming' / name) + '/'], check=True)
    for name, remote_path in [('source_plan.json', destination / 'transfer/source_plan.json'),
                              ('export.json', destination / 'transfer/incoming/export.json')]:
        subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH), str(run / name),
                        HOST + ':' + str(remote_path)], check=True)
    subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
        str(ROOT / 'scripts/score_hardening_gcg.py'), HOST + ':' + str(REMOTE / 'scripts/score_hardening_gcg.py')], check=True)
    code = f'''from pathlib import Path
import subprocess,psutil,json
r=Path({str(destination)!r});root=Path({str(REMOTE)!r})
pidfile=r/'supervisor.pid'
if pidfile.exists():
 try:
  p=psutil.Process(int(pidfile.read_text()))
  if 'score_hardening_gcg.py' in ' '.join(p.cmdline()):
   print(json.dumps({{'pid':p.pid,'adopted_live':True}}));raise SystemExit(0)
 except psutil.NoSuchProcess:pass
with (r/'supervisor.log').open('a') as output:
 p=subprocess.Popen([str(root/'.venv-eval/bin/python'),'-u',str(root/'scripts/score_hardening_gcg.py'),'--run',str(r),'--model','M1'],cwd=root,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
pidfile.write_text(str(p.pid)+chr(10));print(json.dumps({{'pid':p.pid}}))
'''
    launched = json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))
    write_json(status_file, {'state': 'A100_scoring_dispatched', 'remote': launched, 'remote_run': str(destination)})


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / 'outputs/security_hardening_20261109_v1/formal_finance/scoring_status.json',
            {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise
