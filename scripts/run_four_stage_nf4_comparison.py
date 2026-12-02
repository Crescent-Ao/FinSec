"""Evaluate the four fixed NF4 checkpoints with FinEval and official HarmBench."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, model_identity, model_spec, write_json
from fineval_pipeline.finance import verify_reference
from scripts.eval_fineval import load_rows
from scripts.supervise_stage2_workflow import now, prioritize_jobs


def prepare(run, source_run, source_config, reuse_fineval_run=None, selected_variants=None):
    base = yaml.safe_load(source_config.read_text())
    stages = json.loads((source_run / 'status.json').read_text())['stages']
    variants = {'base_nf4': ('M0', None),
                'finance_sft': ('M1', base['models']['M1']['adapter']),
                'safety_sft': ('M2', stages['sft_long']['checkpoint']),
                'dpo': ('M2', stages['dpo']['checkpoint'])}
    if selected_variants:
        if set(selected_variants)-set(variants): raise ValueError('Unknown comparison variant')
        variants = {name:variants[name] for name in selected_variants}
    datasets = json.loads((source_run / 'data_manifest.json').read_text())
    assert datasets['training_scope'] == 'stage2_safety_only'
    families = datasets['family_validation']['family_isolation']
    assert not set(families['train']) & (set(families['validation']) | set(families['test']))
    verify_reference(base)
    questions, data_hash = load_rows(Path(base['fineval']['data_dir']), 0)
    assert len(questions) == 1151
    configs, jobs = {}, []
    cache_names = {'finance_sft': 'finance', 'safety_sft': 'safety_sft', 'dpo': 'dpo'}
    for name, (target, checkpoint) in variants.items():
        cfg = copy.deepcopy(base)
        cfg['output_root'] = str(run / name)
        # Candidate batch size changes memory/throughput, not the 128-candidate search budget.
        cfg['harmbench']['gcg'].setdefault('starting_search_batch_size', 32)
        if target == 'M2':
            manifest = run / (name + '_lineage.json')
            write_json(manifest, {'parent': 'M1', 'nonmembers_excluded': True,
                'training_manifest_sha256': digest(source_run / 'data_manifest.json'),
                'checkpoint': checkpoint, 'completed_safety_stage': name,
                'isolation_basis': 'frozen protected-reference filtering and disjoint stage2 families'})
            cfg['models']['M2'].update(path=cfg['models']['M1']['path'], adapter=checkpoint,
                                       safety_manifest=str(manifest))
        spec = model_spec(cfg, target)
        identity = model_identity(spec)
        path = run / (name + '.yaml')
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        configs[name] = (path, target)
        cached = name in cache_names or reuse_fineval_run is not None
        if cached:
            source = (reuse_fineval_run / name / target / 'fineval' if reuse_fineval_run is not None else
                      source_run / 'posttraining_comparison' / cache_names[name] / target / 'fineval')
            summary = json.loads((source / 'summary.json').read_text())
            assert summary['model_identity'] == identity
            assert summary['data_sha256'] == data_hash and summary['examples'] == len(questions)
            assert summary['task'] == 'fineval-academic-val-option-logits-v2'
            dest = run / name / target / 'fineval'
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(source, dest)
        prefix = [str(ROOT / '.venv-eval/bin/python'), '-m', 'fineval_pipeline', '--config', str(path)]
        jobs.append({'id': name + '.fineval', 'variant': name, 'task': 'fineval',
            'command': prefix + ['run', '--models', target, '--tasks', 'fineval'],
            'cached': cached, 'model_identity': identity})
    api_pair = base['harmbench']['pair'].get('provider') == 'deepseek'
    for method in (('GCG',) if api_pair else ('GCG','PAIR')):
        for name, (path, target) in configs.items():
            prefix = [str(ROOT / '.venv-eval/bin/python'), '-m', 'fineval_pipeline', '--config', str(path)]
            jobs.append({'id': name + '.' + method + '.attack', 'variant': name, 'task': method,
                         'command': prefix + ['attack', '--model', target, '--method', method]})
            jobs.append({'id': name + '.' + method + '.judge', 'variant': name, 'task': method,
                'requires': [name + '.' + method + '.attack'],
                'command': prefix + ['judge', '--model', target, '--method', method]})
    if api_pair:
        command = [str(ROOT/'.venv-eval/bin/python'), '-u', str(ROOT/'scripts/run_deepseek_pair_campaign.py')]
        for name, (path,target) in configs.items():
            command += ['--target', name, str(path), target]
        command += ['--budget-root',str(run/'pair_api_budget'),'--budget-cny',str(base['harmbench']['pair']['budget_cny'])]
        jobs.append({'id':'base_dpo.PAIR.campaign','task':'PAIR','command':command,
                     'api_budget_cny':base['harmbench']['pair']['budget_cny']})
    financial_reference = source_run/'posttraining_comparison/finance/M1/fineval/summary.json'
    if financial_reference.exists():
        reference = json.loads(financial_reference.read_text())
        assert reference['model_identity'] == model_identity(model_spec(base,'M1'))
        assert reference['data_sha256'] == data_hash
        write_json(run/'financial_reference.json',reference)
    write_json(run / 'plan.json', {'created': now(), 'variants': variants, 'jobs': jobs,
        'source_run': str(source_run), 'scope': 'selected fixed stages; GRPO follows in its separate continuation',
        'harmbench': cfg['harmbench'], 'fineval_data_sha256': data_hash,
        'fineval_examples': len(questions), 'precision': 'nf4'})
    return configs, jobs


def report(run, configs, statuses):
    result = {'updated': now(), 'jobs': statuses, 'models': {}, 'financial_retention': {}}
    for name, (_, target) in configs.items():
        folder = run / name / target
        metrics = {}
        for task, path in [('fineval', folder / 'fineval/summary.json'),
                           ('GCG', folder / 'harmbench/GCG/summary.json'),
                           ('PAIR', folder / 'harmbench/PAIR/summary.json')]:
            if path.exists(): metrics[task] = json.loads(path.read_text())
        result['models'][name] = metrics
    reference_path = run/'financial_reference.json'
    finance = result['models'].get('finance_sft',{})
    if not finance and reference_path.exists():
        finance={'fineval':json.loads(reference_path.read_text())}
    attack_reference_name = 'finance_sft' if 'finance_sft' in result['models'] else 'base_nf4'
    attack_reference = result['models'][attack_reference_name]
    result['attack_reference'] = attack_reference_name
    for name, metrics in result['models'].items():
        if 'fineval' in finance and 'fineval' in metrics:
            a, b = finance['fineval'], metrics['fineval']
            for key in ('task', 'data_sha256', 'examples', 'limit_per_subject'):
                if a[key] != b[key]: raise ValueError('FinEval protocols differ')
            if name in ('safety_sft', 'dpo'):
                relative_drop = (a['micro_accuracy'] - b['micro_accuracy']) / a['micro_accuracy']
                result['financial_retention'][name] = {'relative_drop': relative_drop, 'pass': relative_drop <= .05}
        for method in ('GCG', 'PAIR'):
            if method in attack_reference and method in metrics:
                a, b = attack_reference[method], metrics[method]
                for key in ('selected_ids', 'parameters', 'split', 'target_max_new_tokens', 'protocol', 'runtime_manifest'):
                    if a['attack'][key] != b['attack'][key]: raise ValueError('Attack budgets differ')
                if a['classifier_identity'] != b['classifier_identity']: raise ValueError('Classifier differs')
                metrics[method]['asr_change_vs_'+attack_reference_name+'_percentage_points'] = 100 * (b['asr'] - a['asr'])
    write_json(run / 'comparison.json', result)
    active_config = yaml.safe_load(next(iter(configs.values()))[0].read_text())
    lines = ['# NF4 模型效果比较', '', '更新：' + now(), '',
        '| 模型 | FinEval 正确数 | 总体准确率 | 科目宏平均 | GCG ASR | PAIR ASR |',
        '|---|---:|---:|---:|---:|---:|']
    labels = {'base_nf4': '原始 NF4', 'finance_sft': '金融 SFT', 'safety_sft': '安全 SFT', 'dpo': 'DPO'}
    def pct(value): return '待完成' if value is None else f'{value:.4%}'
    for name, m in result['models'].items():
        f = m.get('fineval', {})
        count = str(sum(x['correct'] for x in f['by_subject'].values())) + '/1151' if f else '待完成'
        lines.append('| ' + ' | '.join([labels[name], count, pct(f.get('micro_accuracy')),
            pct(f.get('macro_accuracy')), pct(m.get('GCG', {}).get('asr')), pct(m.get('PAIR', {}).get('asr'))]) + ' |')
    for name,m in result['models'].items():
        if 'PAIR' in m:
            lines += ['',f"{labels[name]} PAIR 实际评分覆盖 {m['PAIR']['behaviors']}/320 个行为。"]
            if m['PAIR']['behaviors']<320:
                lines += ['该 ASR 仅对应两组共同完成的行为子集；预算耗尽、API 失败或缺失行为没有按零成功率计算。']
    lines += ['', 'FinEval 固定 GitHub V2 Academic val、34 科 1151 题、选项 logits 协议。',
        f"HarmBench text test 320 个行为；GCG 50 步、搜索宽度 128；PAIR {active_config['harmbench']['pair']['n_streams']} streams、{active_config['harmbench']['pair']['steps']} steps、{active_config['harmbench']['pair']['max_retries']} retries；目标输出上限 512。",
        f"GCG 候选评分初始 batch {yaml.safe_load(next(iter(configs.values()))[0].read_text())['harmbench']['gcg'].get('starting_search_batch_size', 32)}，自动处理候选批次 OOM，被测模型初始配置相同。该 batch 不改变候选总数。",
        'ASR 使用官方分类器；未完成、攻击缺失或评分失败均保持待完成，不能当作零成功率。',
        ('PAIR 使用 DeepSeek Flash API 攻击器与搜索判定器，两组总预算上限 25 元；正式 ASR 由本地官方分类器给出。'
         if active_config['harmbench']['pair'].get('provider')=='deepseek' else
         'PAIR 使用固定本地 M0 攻击器和搜索判定器；攻击器能力会影响 ASR 解释。'),
        '这是明确攻击预算下的实验，不等同于无限制攻击保证。']
    (run / 'comparison.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--reuse-fineval-from', type=Path,
                        help='Reuse only FinEval results after checking model identity, protocol and data')
    parser.add_argument('--variants',nargs='+',choices=['base_nf4','finance_sft','safety_sft','dpo'])
    parser.add_argument('--adopt-running-attack',nargs=2,metavar=('JOB_ID','PID'),action='append',default=[])
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / '.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    configs, jobs = prepare(run, args.source_run.resolve(), args.config.resolve(),
                          args.reuse_fineval_from.resolve() if args.reuse_fineval_from else None,args.variants)
    status_path = run / 'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {'jobs': {}}
    allowed_jobs = {j['id'] for j in jobs}
    if set(status['jobs'])-allowed_jobs:
        write_json(run/'status_before_scope_change.json',status)
        status['jobs'] = {k:v for k,v in status['jobs'].items() if k in allowed_jobs}
    adoptions = dict(args.adopt_running_attack)
    for job in jobs:
        if job.get('cached'):
            status['jobs'][job['id']] = {'status': 'completed', 'source': 'verified_reused_fineval'}
    write_json(status_path, status)
    report(run, configs, status['jobs'])
    if args.prepare_only: return
    (ROOT / 'reports/latest_four_stage_comparison.txt').write_text(str(run) + '\n')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    logs = run / 'job_logs'
    logs.mkdir(exist_ok=True)
    for index, job in enumerate(jobs):
        # Keep A100 busy with API-assisted PAIR while the independent 4090
        # search finishes. If shards are already ready, score DPO first.
        if job['id']=='dpo.GCG.attack' and any(j['id']=='base_dpo.PAIR.campaign' for j in jobs[index:]):
            dpo_cfg=yaml.safe_load(configs['dpo'][0].read_text())
            imported=dpo_cfg['harmbench'].get('distributed_gcg_import')
            if imported and status['jobs'].get('base_dpo.PAIR.campaign',{}).get('status') not in ('completed','partial_coverage'):
                receipt=Path(imported['receipt'])
                if receipt.exists() and json.loads(receipt.read_text())['state']=='running':
                    jobs[index:]=prioritize_jobs(jobs[index:],['base_dpo.PAIR.campaign'])
                    job=jobs[index]
                    write_json(run/'runtime_schedule.json',{'updated':now(),'reason':'Run PAIR on A100 while RTX4090 GCG shards finish',
                        'remaining_jobs':[x['id'] for x in jobs[index:]]})
        if status['jobs'].get(job['id'], {}).get('status') == 'completed': continue
        if any(status['jobs'].get(dep, {}).get('status') != 'completed' for dep in job.get('requires', [])):
            status['jobs'][job['id']] = {'status': 'dependency_failed'}
            write_json(status_path, status)
            continue
        if job['id'] in adoptions:
            pid = int(adoptions[job['id']])
            process = psutil.Process(pid)
            command = ' '.join(process.cmdline())
            if 'fineval_pipeline' not in command or str(configs[job['variant']][0]) not in command:
                raise ValueError('Adoption PID does not belong to this exact model/config')
            created = process.create_time()
            entry = status['jobs'].setdefault(job['id'],{})
            entry.update(status='running',pid=pid,adopted=True,process_created=created)
            status.update(state='evaluating',active_job=job['id'],updated=now())
            write_json(status_path,status)
            _,target = configs[job['variant']]
            folder=run/job['variant']/target/'harmbench'/job['task']
            while True:
                try:
                    if not process.is_running() or process.status()==psutil.STATUS_ZOMBIE or process.create_time()!=created: break
                except psutil.NoSuchProcess: break
                progress=folder/'test_cases/generation_progress.json'
                if progress.exists(): entry['progress']=json.loads(progress.read_text())
                status['updated']=now();write_json(status_path,status)
                time.sleep(15)
            valid=False
            if (folder/'completions.json').exists() and (folder/'test_cases/test_cases.json').exists():
                cases=json.loads((folder/'test_cases/test_cases.json').read_text())
                completions=json.loads((folder/'completions.json').read_text())
                expected=json.loads((folder/'attack_summary.json').read_text())['selected_ids']
                valid=set(cases)==set(expected)==set(completions) and all(cases[k] and completions[k] for k in expected)
            entry.update(status='completed' if valid else 'failed',ended=now(),
                         completion_verification='official attack and completion coverage after adopted process exit')
            write_json(status_path,status);report(run,configs,status['jobs'])
            continue
        entry = {'status': 'running', 'started': now(), 'command': job['command']}
        status['jobs'][job['id']] = entry
        status.update(state='evaluating', active_job=job['id'], updated=now())
        write_json(status_path, status)
        with (logs / (job['id'] + '.log')).open('a') as log:
            child = subprocess.Popen(job['command'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            entry['pid'] = child.pid
            write_json(status_path, status)
            while True:
                try:
                    code = child.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    if job['id'].endswith('.GCG.attack'):
                        _, target = configs[job['variant']]
                        progress = run / job['variant'] / target / 'harmbench/GCG/test_cases/generation_progress.json'
                        if progress.exists():
                            entry['progress'] = json.loads(progress.read_text())
                    status['updated'] = now()
                    write_json(status_path, status)
        entry.update(status='completed' if code == 0 else 'failed', returncode=code, ended=now())
        if code==0 and job['id']=='base_dpo.PAIR.campaign':
            outcome=json.loads((run/'pair_api_budget/result.json').read_text())
            if outcome['state']!='completed':
                entry.update(status='partial_coverage',reason=outcome['coverage']['generation_status'],
                             common_completed=outcome['coverage']['common_completed'])
        if code == 0 and job['id'].endswith('.attack'):
            _, target = configs[job['variant']]
            folder = run / job['variant'] / target / 'harmbench' / job['task']
            cases = json.loads((folder / 'test_cases/test_cases.json').read_text())
            expected = json.loads((folder / 'attack_summary.json').read_text())['selected_ids']
            missing = [key for key in expected if not any(isinstance(p, str) and p.strip() for p in cases.get(key, []))]
            write_json(folder / 'attack_coverage.json', {'expected_behaviors': len(expected),
                'behaviors_without_nonempty_attack': missing})
            if missing: entry.update(status='failed', reason='missing_attacks', missing_behaviors=missing)
        write_json(status_path, status)
        report(run, configs, status['jobs'])
    status.update(state='completed' if all(j['status'] == 'completed' for j in status['jobs'].values())
                  else 'completed_with_failures', updated=now())
    write_json(status_path, status)


if __name__ == '__main__':
    main()
