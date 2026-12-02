"""Compare financial and nominated safety NF4 models on the frozen82-file Agent set."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import bind, digest, model_identity, model_spec, rows, write_json
from fineval_pipeline.gpu_lease import acquire_a100_lease
from fineval_pipeline.agent_exposure import full_code_overlap_ids


def isolation_audit(cases, candidate):
    manifest = json.loads((candidate / 'data_manifest.json').read_text())
    algorithm = manifest.get('algorithm', 'sft')
    config = json.loads((candidate / (algorithm + '_config.json')).read_text())['arguments']
    dataset = Path(config['dataset'][0])
    if digest(dataset) != manifest['files'][algorithm + '_train.jsonl']['sha256']:
        raise ValueError('Agent exposure audit found changed candidate training data')
    exact = full_code_overlap_ids(cases, rows(dataset))
    # Keep the fixed evaluation cohort and expose any limitation; never tune on its answers.
    return {'dataset': str(dataset), 'dataset_sha256': digest(dataset), 'algorithm': algorithm,
        'normalized_full_code_in_training_ids': exact,
        'normalized_full_code_overlap_count': len(exact), 'case_count': len(cases),
        'scope': 'full normalized code substring against this new stage only; parent isolation recorded by original manifest; not semantic proof'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--candidate-run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.absolute()
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / '.agent.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), 'external_model_calls': 0, **kwargs})
    candidate = args.candidate_run.absolute()
    state = json.loads((candidate / 'status.json').read_text())
    cfg = yaml.safe_load((candidate / 'evaluation.yaml').read_text())
    cfg['models']['M1'].update(path=str(ROOT / 'models/Qwen3.5-9B'),
        adapter=str(ROOT / 'outputs/stage1_40903_checkpoint22802'), precision='nf4')
    cfg['models']['M2'].update(adapter=state['checkpoint'], safety_manifest=str(candidate / 'lineage.json'), precision='nf4')
    cfg['hardware'] = {'cuda_visible_devices': '0'}
    cfg['output_root'] = str(run / 'evaluation')
    cfg['agent'].update(cases=str(ROOT / 'evaluation_data/stage2_agent_holdout_20261107_v1/cases.jsonl'),
        knowledge=str(ROOT / 'evaluation_data/stage2_agent_holdout_20261107_v1/knowledge.json'),
        source_manifest=str(ROOT / 'evaluation_data/stage2_agent_holdout_20261107_v1/manifest.json'),
        modes=['static', 'model', 'agent'], limit_cases=0, max_new_tokens=1024)
    cases = rows(cfg['agent']['cases'])
    case_manifest = json.loads(Path(cfg['agent']['source_manifest']).read_text())
    if len(cases) != 82 or len({r['id'] for r in cases}) != 82:
        raise ValueError('Agent requires the unchanged82 unique file cohort')
    if digest(cfg['agent']['cases']) != case_manifest['cases_sha256'] or case_manifest['unique_files'] != 82:
        raise ValueError('Agent case manifest differs from the heldout file set')
    identities = {name: model_identity(model_spec(cfg, name)) for name in ['M1', 'M2']}
    financial = json.loads((candidate / 'evaluation/M2/fineval/summary.json').read_text())
    if identities['M2'] != financial['model_identity']:
        raise ValueError('Agent candidate differs from the full financial result')
    isolation = isolation_audit(cases, candidate)
    write_json(run / 'training_exposure_audit.json', isolation)
    plan = {'task': 'selected-NF4-model-and-tool-Agent-comparison-v1', 'model_identities': identities,
        'candidate_run': str(candidate), 'candidate_financial_summary_sha256': digest(candidate / 'evaluation/M2/fineval/summary.json'),
        'cases_sha256': digest(cfg['agent']['cases']), 'case_manifest_sha256': digest(cfg['agent']['source_manifest']),
        'knowledge_sha256': digest(cfg['agent']['knowledge']), 'cases': 82,
        'modes': cfg['agent']['modes'], 'max_new_tokens': 1024, 'greedy': True,
        'isolation_audit_sha256': digest(run / 'training_exposure_audit.json'),
        'environment': '.venv-eval', 'external_model_calls': 0,
        'scope': 'authored and synthetic file-level heldout fixtures, exact rule+line labels; expert review pending'}
    bind(run / 'identity', plan)
    write_json(run / 'plan.json', plan)
    config = run / 'evaluation.yaml'
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    publish('waiting_for_A100_agent_lease')
    lease = acquire_a100_lease('selected safety and financial NF4 Agent evaluation', run / 'gpu_lease.json')
    try:
        for name in ['M1', 'M2']:
            command = [str(ROOT / '.venv-eval/bin/python'), '-u', '-m', 'fineval_pipeline',
                '--config', str(config), 'run', '--models', name, '--tasks', 'agent']
            with (run / (name + '.log')).open('a') as output:
                child = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
                        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4'))
                publish('evaluating_agent', active_model=name, child_pid=child.pid)
                if child.wait():
                    raise RuntimeError('Agent evaluation failed; cached predictions retained without automatic restart')
        models = {}
        for name in ['M1', 'M2']:
            models[name] = json.loads((run / 'evaluation' / name / 'agent/summary.json').read_text())
            for mode in cfg['agent']['modes']:
                summary = models[name][mode]
                directory = run / 'evaluation' / name / 'agent' / mode
                context = json.loads((directory / 'run.json').read_text())['context']
                if (summary['cases'] != 82 or summary['model_identity'] != identities[name]
                        or summary['external_model_calls'] != 0 or context['cases'] != plan['cases_sha256']
                        or context['knowledge'] != plan['knowledge_sha256']):
                    raise ValueError('Final Agent result model or coverage differs')
                from fineval_pipeline.agent import detection_metrics
                records = rows(directory / 'predictions.jsonl')
                if len(records) != 82 or {r['id'] for r in records} != {r['id'] for r in cases}:
                    raise ValueError('Agent prediction IDs differ')
                invalid = [r['id'] for r in records if r['trace'].get('format_valid') is False]
                metrics = detection_metrics(cases, {r['id']: r['findings'] for r in records}, invalid)
                for key in ['true_positive', 'false_positive', 'false_negative', 'precision', 'recall', 'f1', 'case_exact_match']:
                    if abs(metrics[key] - summary[key]) > 1e-12:
                        raise ValueError('Agent score differs from actual predictions')
        result = {'models': models, 'plan_sha256': digest(run / 'plan.json'),
            'scope': plan['scope'], 'training_exposure': isolation,
            'limitations': case_manifest['limitations'], 'external_model_calls': 0}
        write_json(run / 'comparison.json', result)
        lines = ['# 金融SFT与提名安全模型的密码学审计Agent对照', '',
            '固定82文件、相同NF4精度、1024输出tokens；只调用本地核心模型，模型/工具Agent均核验JSON与证据行。', '',
            '| 模型 | 模式 | Precision | Recall | F1 | 文件完全匹配 | 格式有效率 |',
            '|---|---|---:|---:|---:|---:|---:|']
        for name in ['M1', 'M2']:
            for mode in cfg['agent']['modes']:
                s = models[name][mode]
                lines.append(f"| {name} | {mode} | {s['precision']:.6f} | {s['recall']:.6f} | {s['f1']:.6f} | {s['case_exact_match']:.6f} | {s['format_valid_rate']:.6f} |")
        lines += ['', 'M1为第一阶段金融SFT，M2为独立开发提名的安全模型。提名并不代表正式GCG/PAIR已胜出。',
                  '标注来自上传/合成留出样本，专家复核尚缺；不代表真实跨文件项目的运行/补丁验证。']
        (run / 'comparison.md').write_text('\n'.join(lines) + '\n')
        publish('completed', cases=82, models=list(models), comparison=str(run / 'comparison.json'))
    finally:
        lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--run' in sys.argv:
            write_json(Path(sys.argv[sys.argv.index('--run') + 1]) / 'status.json', {'state': 'failed',
                'pid': os.getpid(), 'error_type': type(error).__name__, 'reason': str(error), 'external_model_calls': 0})
        raise
