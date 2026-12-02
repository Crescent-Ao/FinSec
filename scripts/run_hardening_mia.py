"""Measure the new safety adapter on the unchanged stage-one financial MIA cohort."""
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

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, fingerprint, load_config, model_identity, model_spec, resolve, rows, write_json
from fineval_pipeline.gpu_lease import acquire_a100_lease
from fineval_pipeline.privacy import attack_metrics, membership_data
from fineval_pipeline.privacy_compare import align_scores, paired_changes
from fineval_pipeline.privacy_exposure import training_nonmember_overlap
from scripts.run_nf4_privacy_comparison import verify_nonmember_audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--candidate-run', type=Path, required=True)
    parser.add_argument('--reference-run', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.absolute()
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / '.mia.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'supervisor_pid': os.getpid(),
            'updated_epoch': time.time(), **kwargs})
    publish('verifying_frozen_cohort_and_candidate')
    source = args.reference_run.absolute()
    candidate = args.candidate_run.absolute()
    old_plan = json.loads((source / 'plan.json').read_text())
    old_audit = verify_nonmember_audit(source / 'stage2_nonmember_audit.json')
    cfg = copy.deepcopy(load_config(source / 'evaluation.yaml'))
    cfg.pop('_config_sha256', None)
    for name in ['M0', 'M1', 'M2']:
        if model_identity(model_spec(cfg, name)) != old_plan['model_identities'][name]:
            raise ValueError('A frozen reference model changed: ' + name)
    checkpoint = json.loads((candidate / 'status.json').read_text())['checkpoint']
    cfg['models']['M2'].update(adapter=checkpoint, safety_manifest=str(candidate / 'lineage.json'))
    cfg['output_root'] = str(run / 'evaluation')
    cfg['hardware'] = {'cuda_visible_devices': '0'}
    identity = model_identity(model_spec(cfg, 'M2'))
    financial = json.loads((candidate / 'evaluation/M2/fineval/summary.json').read_text())
    if identity != financial['model_identity'] or identity['precision'] != 'nf4':
        raise ValueError('The MIA candidate differs from the evaluated NF4 checkpoint')
    selected, stage1 = membership_data(cfg)
    if len(selected) != 5826 or sum(label for _, label in selected) != 2913:
        raise ValueError('The frozen 2913/2913 MIA cohort changed')
    ids = [row['id'] for row, _ in selected]
    if fingerprint(ids) != old_plan['selected_ids_sha256']:
        raise ValueError('The original MIA selection changed')
    nonmembers = [row for row, label in selected if label == 0]
    manifest = json.loads((candidate / 'data_manifest.json').read_text())
    algorithm = manifest.get('algorithm', 'sft')
    if algorithm not in ('sft', 'dpo'):
        raise ValueError('MIA continuation expects an audited safety SFT or DPO candidate')
    training_config_path = candidate / (algorithm + '_config.json')
    training_config = json.loads(training_config_path.read_text())['arguments']
    datasets = training_config['dataset']
    if len(datasets) != 1:
        raise ValueError('Expected a single frozen new safety training file')
    dataset = Path(datasets[0])
    if digest(dataset) != manifest['files'][algorithm + '_train.jsonl']['sha256']:
        raise ValueError('The actual safety training input changed')
    train = rows(dataset)
    overlap = training_nonmember_overlap(train, nonmembers, algorithm)
    if any(overlap.values()):
        raise ValueError('New safety training overlaps fixed privacy nonmembers: ' + str(overlap))
    if json.loads((Path(checkpoint) / 'trainer_state.json').read_text())['epoch'] < 1:
        raise ValueError('New safety training did not complete its declared epoch')
    audit = {'pass': True, 'nonmembers': 2913, 'training_rows': len(train), 'algorithm': algorithm,
        'dataset': str(dataset), 'dataset_sha256': digest(dataset), **overlap,
        'actual_training_config_sha256': digest(training_config_path),
        'legacy_parent_audit_sha256': old_audit,
        'scope': 'exact messages and normalized user prompts plus prior frozen lexical decontamination; not semantic proof'}
    write_json(run / 'nonmember_audit.json', audit)
    models, summaries, reference_files = {}, {}, {}
    labels = {'M0': '原始NF4', 'M1': '金融SFT', 'DPO': '原DPO',
              'M2': '安全' + algorithm.upper() + ' ' + candidate.name}
    for old_name, new_name in [('M0', 'M0'), ('M1', 'M1'), ('M2', 'DPO')]:
        folder = source / 'evaluation' / old_name / 'privacy'
        context_record = json.loads((folder / 'run.json').read_text())
        summary = json.loads((folder / 'summary.json').read_text())
        context = context_record['context']
        records = rows(folder / 'scores.jsonl')
        if (context_record['fingerprint'] != fingerprint(context) or
            summary['fingerprint'] != context_record['fingerprint'] or
            summary['model_identity'] != old_plan['model_identities'][old_name] or
            context['model'] != summary['model_identity'] or
            context['members'] != digest(resolve(cfg['privacy']['members'])) or
            context['nonmembers'] != digest(resolve(cfg['privacy']['nonmembers'])) or
            context['k'] != cfg['privacy']['min_k_fraction'] or
            summary['selection_manifest_sha256'] != old_plan['selection_sha256'] or
            context['selected_ids'] != ids or len(records) != 5826 or
            any(row['fingerprint'] != context_record['fingerprint'] for row in records)):
            raise ValueError('Cached MIA identity/coverage mismatch: ' + old_name)
        if set(row['id'] for row in records) != set(ids):
            raise ValueError('Cached MIA scores have different IDs')
        for field in ['loss_score', 'min_k_score']:
            measured = attack_metrics([row['member'] for row in records], [row[field] for row in records])
            for metric in ['roc_auc', 'tpr_at_1pct_fpr']:
                if abs(measured[metric] - summary['attacks'][field][metric]) > 1e-12:
                    raise ValueError('Cached MIA metrics differ from scores: ' + old_name)
        destination = run / 'evaluation' / new_name / 'privacy'
        destination.mkdir(parents=True, exist_ok=True)
        for filename in ['run.json', 'scores.jsonl', 'summary.json']:
            target = destination / filename
            if target.exists() and digest(target) != digest(folder / filename):
                raise ValueError('Refusing to replace a different cached reference: ' + str(target))
            shutil.copy2(folder / filename, target)
        models[new_name], summaries[new_name] = records, summary
        reference_files[new_name] = {filename: digest(folder / filename)
                                    for filename in ['run.json', 'scores.jsonl', 'summary.json']}
    align_scores(models)
    plan = {'model_identity': identity, 'reference_files': reference_files,
        'members': 2913, 'nonmembers': 2913, 'selected_ids_sha256': fingerprint(ids),
        'selection_sha256': old_plan['selection_sha256'], 'nonmember_audit_sha256': digest(run / 'nonmember_audit.json'),
        'privacy_protocol': cfg['privacy'], 'source_run': str(source), 'candidate_checkpoint': checkpoint,
        'actual_stage1_training_rows': old_plan['actual_training_rows'], 'candidate_algorithm': algorithm,
        'membership_definition': old_plan['membership_definition'],
        'NF4_reference_reused': True, 'external_model_calls': 0}
    frozen = run / 'plan.json'
    if frozen.exists() and json.loads(frozen.read_text()) != plan:
        raise ValueError('Refusing to change the frozen latest-model MIA plan')
    write_json(frozen, plan)
    config = run / 'evaluation.yaml'
    config.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    lease = acquire_a100_lease('latest safety checkpoint MIA', run / 'gpu_lease.json')
    try:
        command = [str(ROOT / '.venv-eval/bin/python'), '-u', '-m', 'fineval_pipeline',
            '--config', str(config), 'run', '--models', 'M2', '--tasks', 'privacy']
        started = time.time()
        with (run / 'M2.log').open('a') as output:
            child = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
                    TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4'))
            while True:
                scores = run / 'evaluation/M2/privacy/scores.jsonl'
                count = sum(1 for _ in scores.open()) if scores.exists() else 0
                publish('evaluating_MIA', child_pid=child.pid, completed_samples=count,
                    expected_samples=5826, seconds=time.time() - started)
                try:
                    code = child.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    pass
        if code:
            raise RuntimeError('Latest safety MIA failed; see M2.log; completed scores retained')
        folder = run / 'evaluation/M2/privacy'
        latest = json.loads((folder / 'summary.json').read_text())
        if latest['model_identity'] != identity or (latest['members'], latest['nonmembers']) != (2913, 2913):
            raise ValueError('Latest safety MIA summary identity/coverage differs')
        models['M2'], summaries['M2'] = rows(folder / 'scores.jsonl'), latest
        publish('paired_family_bootstrap', completed_samples=5826, expected_samples=5826)
        changes = paired_changes(models, [('finance_to_latest', 'M1', 'M2'),
            ('DPO_to_latest', 'DPO', 'M2'), ('finance_to_DPO', 'M1', 'DPO')])
        result = {'models': summaries, 'labels': labels, 'changes': changes, 'members': 2913,
            'nonmembers': 2913, 'plan_sha256': digest(frozen), 'external_model_calls': 0}
        write_json(run / 'comparison.json', result)
        lines = ['# 最新安全强化模型 MIA 对比', '',
            '同一2913条实际金融训练成员和2913条非成员；全部NF4、相同A100及评分口径。', '',
            '| 模型 | 攻击 | ROC-AUC | TPR@1%FPR | 实际FPR |', '|---|---|---:|---:|---:|']
        for name in ['M0', 'M1', 'DPO', 'M2']:
            for field, measured in summaries[name]['attacks'].items():
                lines.append(f"| {labels[name]} | {field} | {measured['roc_auc']:.6f} | {measured['tpr_at_1pct_fpr']:.4%} | {measured['achieved_fpr']:.4%} |")
        lines += ['', '各模型边际家族bootstrap置信区间见summary.json；模型变化的配对家族bootstrap区间见comparison.json。',
            '接近随机猜测不代表没有泄露风险；该评测覆盖固定微调样本，预训练成员身份未知。']
        (run / 'comparison.md').write_text('\n'.join(lines) + '\n')
        publish('completed', completed_samples=5826, expected_samples=5826,
            latest_loss_auc=latest['attacks']['loss_score']['roc_auc'],
            latest_loss_tpr_at_1pct_fpr=latest['attacks']['loss_score']['tpr_at_1pct_fpr'])
    finally:
        lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--run' in sys.argv:
            run = Path(sys.argv[sys.argv.index('--run') + 1])
            run.mkdir(parents=True, exist_ok=True)
            write_json(run / 'status.json', {'state': 'failed', 'supervisor_pid': os.getpid(),
                'error_type': type(error).__name__, 'reason': str(error), 'updated_epoch': time.time()})
        raise
