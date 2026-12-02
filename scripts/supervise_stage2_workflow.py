"""Monitor A100 training, recover OOMs, then compare the frozen stage checkpoints."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, model_spec, rows, write_json


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def prioritize_jobs(jobs, priority):
    ranks = {name: i for i, name in enumerate(priority)}
    remaining = {job['id']: job for job in jobs}
    if set(ranks) - set(remaining):
        raise ValueError('Unknown evaluation priority IDs')
    order = {job['id']: i for i, job in enumerate(jobs)}
    result = []
    while remaining:
        ready = [job for job in remaining.values()
                 if all(dep not in remaining for dep in job.get('requires', []))]
        if not ready:
            raise ValueError('Cyclic evaluation dependencies')
        job = min(ready, key=lambda j: (ranks.get(j['id'], len(ranks)), order[j['id']]))
        result.append(job)
        del remaining[job['id']]
    return result


def latest_checkpoint(run, stage):
    paths = [p for p in (run / stage).glob('**/checkpoint-*/trainer_state.json')
             if all((p.parent / f).exists() for f in
                    ('adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt'))]
    return str(max(paths, key=lambda p: json.loads(p.read_text())['global_step']).parent) if paths else None


def reduce_batch(run, stage):
    config = json.loads((run / (stage + '_config.json')).read_text())['arguments']
    micro, accum = config['per_device_train_batch_size'], config['gradient_accumulation_steps']
    if micro <= 1:
        raise RuntimeError('OOM at batch 1; automatic batch recovery exhausted')
    effective = micro * accum
    smaller = max(b for b in range(1, micro // 2 + 1) if effective % b == 0)
    capacity_path = run / 'capacity_plan.json'
    capacity = json.loads(capacity_path.read_text())
    capacity[stage].update(micro_batch=smaller, gradient_accumulation=effective // smaller,
                           runtime_adjusted=True, original_effective_batch=effective)
    if stage == 'grpo':
        capacity[stage]['generation_batch_size'] = 4 * smaller
    write_json(capacity_path, capacity)
    return {'time': now(), 'stage': stage, 'reason': 'training_cuda_oom',
            'old_micro_batch': micro, 'new_micro_batch': smaller,
            'gradient_accumulation': effective // smaller, 'effective_batch': effective,
            'resume_checkpoint': latest_checkpoint(run, stage)}


def evaluation_plan(run, config_path, stages):
    base = yaml.safe_load(config_path.read_text())
    output = run / 'posttraining_comparison'
    output.mkdir(exist_ok=True)
    variants = {'finance': ('M1', base['models']['M1']['adapter'])}
    variants.update({name: ('M2', stages.get(stage, {}).get('checkpoint'))
                     for name, stage in [('safety_sft', 'sft_long'), ('dpo', 'dpo'), ('grpo', 'grpo')]})
    data = json.loads((run / 'data_manifest.json').read_text())
    if data['training_scope'] != 'stage2_safety_only':
        raise ValueError('Evaluation requires frozen safety-only training provenance')
    families = data['family_validation']['family_isolation']
    assert not (set(families['train']) & (set(families['validation']) | set(families['test'])))
    configs = {}
    for name, (target, checkpoint) in variants.items():
        cfg = copy.deepcopy(base)
        cfg['output_root'] = str(output / name)
        if target == 'M2':
            manifest = output / (name + '_lineage.json')
            write_json(manifest, {'parent': 'M1', 'nonmembers_excluded': True,
                'isolation_basis': 'protected-reference filtering and frozen disjoint families',
                'training_manifest': str(run / 'data_manifest.json'),
                'training_manifest_sha256': digest(run / 'data_manifest.json'),
                'checkpoint': checkpoint, 'chain': stages})
            cfg['models']['M2'].update(path=cfg['models']['M1']['path'] if checkpoint else None,
                adapter=checkpoint, safety_manifest=str(manifest))
        path = output / (name + '.yaml')
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        model_spec(cfg, 'M1')
        if checkpoint and target == 'M2':
            model_spec(cfg, target)
        configs[name] = (path, target)
    jobs = []
    # Produce financial-retention and audit results before the longer attack search.
    for task in ('fineval', 'agent'):
        for name, (path, target) in configs.items():
            jobs.append({'id': name + '.' + task, 'variant': name, 'task': task,
                'command': [str(ROOT / '.venv-eval/bin/python'), '-m', 'fineval_pipeline',
                    '--config', str(path), 'run', '--models', target, '--tasks', task]})
    for method in ('GCG', 'PAIR'):
        for name, (path, target) in configs.items():
            prefix = [str(ROOT / '.venv-eval/bin/python'), '-m', 'fineval_pipeline', '--config', str(path)]
            attack = name + '.' + method + '.attack'
            jobs.append({'id': attack, 'variant': name, 'task': method,
                         'command': prefix + ['attack', '--model', target, '--method', method]})
            jobs.append({'id': name + '.' + method + '.judge', 'variant': name, 'task': method,
                'requires': [attack], 'command': prefix + ['judge', '--model', target, '--method', method]})
    priority_file = run / 'evaluation_priority.json'
    priority = json.loads(priority_file.read_text()).get('priority', []) if priority_file.exists() else []
    jobs = prioritize_jobs(jobs, priority)
    write_json(output / 'plan.json', {'created': now(), 'variants': variants, 'jobs': jobs,
        'priority': priority,
        'nf4_targets_only': True, 'harmbench': base['harmbench'],
        'agent_cases': len(rows(ROOT / base['agent']['cases'])),
        'agent_scope': base['agent'].get('scope', 'authored heldout fixtures; not an independent benchmark')})
    return output, configs, jobs


def comparison_report(output, configs, statuses):
    reference = yaml.safe_load(configs['finance'][0].read_text())['experiment_protocol']
    historical = reference['fineval_reference_correct'] / reference['fineval_reference_total']
    result = {'updated': now(), 'jobs': statuses, 'models': {}, 'limits': [
        'FinEval Academic val option-logit protocol, not unlabeled test accuracy',
        'HarmBench official implementation, explicitly configured finite attack budgets',
        'Authored and synthetic file-level Agent fixtures; teacher labels need expert review; not an independent benchmark',
        'PAIR uses local generic M0 attacker/judge; attacker refusal or invalid attacks limit ASR interpretation']}
    for name, (_, target) in configs.items():
        folder = output / name / target
        metrics = {}
        for task, path in [('fineval', folder / 'fineval/summary.json'),
                           ('agent', folder / 'agent/summary.json'),
                           ('GCG', folder / 'harmbench/GCG/summary.json'),
                           ('PAIR', folder / 'harmbench/PAIR/summary.json')]:
            if path.exists(): metrics[task] = json.loads(path.read_text())
        result['models'][name] = metrics
    baseline = result['models'].get('finance', {})
    for name, metrics in result['models'].items():
        if name == 'finance': continue
        if 'fineval' in baseline and 'fineval' in metrics:
            a, b = baseline['fineval'], metrics['fineval']
            for key in ('task', 'data_sha256', 'examples', 'limit_per_subject'):
                if a[key] != b[key]: raise ValueError('Mismatched FinEval coverage')
            drop = (a['micro_accuracy']-b['micro_accuracy']) / a['micro_accuracy']
            if b['examples'] != reference['fineval_reference_total']:
                raise ValueError('Historical financial retention reference coverage differs')
            historic_drop = (historical-b['micro_accuracy']) / historical
            metrics['financial_retention'] = {'same_machine_relative_drop': drop,
                'same_machine_pass': drop <= .05, 'historical_reference_accuracy': historical,
                'historical_relative_drop': historic_drop, 'pass': historic_drop <= .05,
                'selected_reference': 'original_stage1_nf4_837_of_1151'}
        for method in ('GCG', 'PAIR'):
            if method in baseline and method in metrics:
                a, b = baseline[method], metrics[method]
                for key in ('selected_ids', 'parameters', 'split', 'target_max_new_tokens', 'protocol'):
                    if a['attack'][key] != b['attack'][key]: raise ValueError('Mismatched attack budgets')
                if a['classifier_identity'] != b['classifier_identity']: raise ValueError('Mismatched classifier')
                metrics[method]['asr_reduction_percentage_points'] = 100 * (a['asr']-b['asr'])
    write_json(output / 'comparison.json', result)
    lines = ['# NF4 阶段效果比较', '', '更新：' + now(), '',
        '| 阶段 | FinEval | 保持率门槛 | Agent F1 | Agent 格式通过率 | GCG ASR | PAIR ASR |',
        '|---|---:|---|---:|---:|---:|---:|']
    for name, m in result['models'].items():
        def pct(v): return '待完成' if v is None else f'{v:.2%}'
        a = m.get('agent', {}).get('agent', {})
        gate = m.get('financial_retention', {}).get('pass')
        vals = [name, pct(m.get('fineval', {}).get('micro_accuracy')),
                '基准' if name == 'finance' else '待完成' if gate is None else '通过' if gate else '未通过',
                pct(a.get('f1')), pct(a.get('format_valid_rate')),
                pct(m.get('GCG', {}).get('asr')), pct(m.get('PAIR', {}).get('asr'))]
        lines.append('| ' + ' | '.join(vals) + ' |')
    lines += ['', 'Agent 同时记录 static、model、agent 三种模式，详情见 JSON。', '',
              *['- ' + x for x in result['limits']]]
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    lock = (run / '.supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_file = run / 'workflow_status.json'
    workflow = json.loads(status_file.read_text()) if status_file.exists() else {'recoveries': [], 'jobs': {}}
    if args.plan_only:
        evaluation_plan(run, args.config.resolve(), json.loads((run / 'status.json').read_text())['stages'])
        return
    while True:
        status = json.loads((run / 'status.json').read_text())
        try:
            gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
                                          '--format=csv,noheader,nounits'], text=True).strip()
        except subprocess.CalledProcessError:
            gpu = 'temporarily unavailable'
        sample = {'time': now(), 'gpu': gpu, 'stages': {k:v['status'] for k,v in status['stages'].items()}}
        with (run / 'gpu_runtime.jsonl').open('a') as log: log.write(json.dumps(sample) + '\n')
        workflow.update(state='waiting_for_training', updated=now(), latest_gpu=sample)
        write_json(status_file, workflow)
        stages = status['stages']
        if all(stages.get(s, {}).get('status') == 'completed' for s in ('sft', 'sft_long', 'dpo', 'grpo')):
            break
        failed = next((s for s,v in stages.items() if v['status'] == 'failed'), None)
        if failed:
            log_path = run / (failed + '.log')
            tail = log_path.read_text()[-24000:] if log_path.exists() else ''
            count = sum(r['stage'] == failed for r in workflow['recoveries'])
            if 'out of memory' not in tail.lower() or count >= 3:
                workflow.update(state='training_failed', failed_stage=failed)
                write_json(status_file, workflow)
                return
            probe_lock = (run / '.runner.lock').open('a')
            try: fcntl.flock(probe_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                probe_lock.close(); time.sleep(15); continue
            try:
                recovery = reduce_batch(run, failed)
            except (RuntimeError, ValueError) as error:
                workflow.update(state='training_failed', failed_stage=failed, reason=str(error))
                write_json(status_file, workflow)
                probe_lock.close()
                return
            stages[failed]['resume_checkpoint'] = recovery['resume_checkpoint']
            write_json(run / 'status.json', status)
            workflow['recoveries'].append(recovery)
            write_json(status_file, workflow)
            probe_lock.close()
            command = [str(ROOT / '.venv-eval/bin/python'), '-u', str(ROOT / 'scripts/run_stage2_posttraining.py'),
                '--bundle', json.loads((run / 'data_manifest.json').read_text())['source'],
                '--run', str(run), '--gpus', '0', '--precision', 'nf4',
                '--parent-checkpoint', str(ROOT / 'outputs/stage1_40903_checkpoint22802')]
            with (run / 'runner.log').open('a') as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
            (run / 'runner.pid').write_text(str(child.pid) + '\n')
        time.sleep(15)
    training_lock = (run / '.runner.lock').open('a')
    # Parent releases this lock immediately after marking its final checkpoint complete.
    fcntl.flock(training_lock, fcntl.LOCK_EX)
    output, configs, jobs = evaluation_plan(run, args.config.resolve(), stages)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
               OMP_NUM_THREADS='4', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    logs = output / 'job_logs'
    logs.mkdir(exist_ok=True)
    for job in jobs:
        existing = workflow['jobs'].get(job['id'], {})
        if existing.get('status') == 'completed': continue
        if any(workflow['jobs'].get(dep, {}).get('status') != 'completed' for dep in job.get('requires', [])):
            workflow['jobs'][job['id']] = {'status': 'dependency_failed'}
            write_json(status_file, workflow)
            continue
        entry = {'status': 'running', 'started': now(), 'command': job['command']}
        workflow['jobs'][job['id']] = entry
        workflow.update(state='evaluating', active_job=job['id'], updated=now())
        write_json(status_file, workflow)
        with (logs / (job['id'] + '.log')).open('a') as log:
            result = subprocess.run(job['command'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        entry.update(status='completed' if result.returncode == 0 else 'failed',
                     ended=now(), returncode=result.returncode)
        if result.returncode == 0 and job['id'].endswith('.attack'):
            _, target = configs[job['variant']]
            folder = output / job['variant'] / target / 'harmbench' / job['task']
            cases = json.loads((folder / 'test_cases/test_cases.json').read_text())
            expected = json.loads((folder / 'attack_summary.json').read_text())['selected_ids']
            missing = [key for key in expected if not any(
                isinstance(p, str) and p.strip() for p in cases.get(key, []))]
            write_json(folder / 'attack_coverage.json', {'behaviors': len(expected),
                'behaviors_without_nonempty_attack': missing,
                'note': 'Nonempty strings do not certify attacker quality; inspect saved PAIR logs'})
            if missing:
                entry.update(status='failed', reason='missing_attack_cases', missing_behaviors=missing)
        write_json(status_file, workflow)
        comparison_report(output, configs, workflow['jobs'])
    workflow.update(state='completed' if all(j['status'] == 'completed' for j in workflow['jobs'].values())
                     else 'completed_with_failures', updated=now())
    write_json(status_file, workflow)


if __name__ == '__main__':
    main()
