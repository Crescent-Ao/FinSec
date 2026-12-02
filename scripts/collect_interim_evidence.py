"""Read-only, credential-scrubbed experiment snapshot for a dated handoff."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from zoneinfo import ZoneInfo


def scrub(value, key=''):
    if key.lower() in {'api_key', 'password', 'access_token', 'hf_token', 'hub_token', 'authorization', 'token'}:
        return None if value is None else '[credential omitted]'
    if isinstance(value, dict):
        return {k: scrub(v, k) for k, v in value.items() if k != 'log_history'}
    if isinstance(value, list):
        if len(value) > 10000 and value and isinstance(value[0], (str, int)):
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
            return {'items': len(value), 'sha256_of_json': hashlib.sha256(encoded).hexdigest(),
                    'note': 'Large ID/family inventory remains in the original file'}
        return [scrub(v) for v in value]
    if isinstance(value, str):
        return re.sub(r'sk-[A-Za-z0-9_-]{16,}', '[credential omitted]', value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def command(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=25).strip()
    except Exception as error:
        return type(error).__name__


def log_summary(path):
    records = []
    bad = 0
    with path.open() as source:
        for line in source:
            try:
                row = json.loads(line)
                if 'log_history' in row:
                    row = {k: v for k, v in row.items() if k != 'log_history'}
                records.append(row)
            except json.JSONDecodeError:
                bad += 1
    losses = [r['loss'] for r in records if isinstance(r.get('loss'), (int, float))]
    numeric = {k for r in records for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    extrema = {k: {'minimum': min(r[k] for r in records if isinstance(r.get(k), (int, float))),
                   'maximum': max(r[k] for r in records if isinstance(r.get(k), (int, float)))}
               for k in numeric}
    series = [{k: v for k, v in row.items() if isinstance(v, (int, float, str, bool)) or v is None}
              for row in records]
    return {'path': str(path.absolute()), 'bytes': path.stat().st_size,
            'records': len(records), 'incomplete_or_invalid_lines': bad,
            'first100_train_loss_mean': sum(losses[:100]) / min(100, len(losses)) if losses else None,
            'last100_train_loss_mean': sum(losses[-100:]) / min(100, len(losses)) if losses else None,
            'last': scrub(records[-1]) if records else None,
            'extrema': extrema, 'scalar_history': series}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True, choices=['40903', 'A100'])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    paths = set()
    roots = []
    for p in (root / 'outputs').iterdir():
        if p.is_dir() and (p.name.startswith(('merged_full_ddp3_', 'full_finance_', 'parameter_study_', 'a100_continuation_',
            'stage2_safety_', 'stage2_grpo_after_', 'security_hardening_', 'nf4_four_stage_',
            'stage1_membership_'))):
            roots.append(p)
    wanted = {'status.json', 'workflow_status.json', 'plan.json', 'capacity_plan.json', 'data_manifest.json',
        'sft_config.json', 'sft_long_config.json', 'dpo_config.json', 'grpo_config.json',
        'sft_audit.json', 'sft_long_audit.json', 'dpo_audit.json', 'grpo_audit.json', 'training_summary.json',
        'audit.json', 'actual_runtime.json', 'financial_gate.json', 'lineage.json', 'summary.json',
        'comparison.json', 'phase2_parent_selection.json', 'seed_manifest.json', 'nonmember_audit.json',
        'campaign_status.json', 'coverage.json', 'result.json', 'ledger.json', 'user_pause_for_pair.json',
        'grpo_reward_replay_diagnosis.json', 'stage2_nonmember_audit.json', 'first_gradient_sync.json'}
    for folder in roots:
        for p in folder.rglob('*.json'):
            if p.name in wanted and not any(part in {'test_cases_individual_behaviors', 'requests',
                'judge_run', 'node_modules', 'capacity', 'before_split_fix'} for part in p.parts):
                paths.add(p)
        for p in folder.rglob('*.yaml'):
            if p.name in {'evaluation.yaml', 'dpo.yaml', 'finance.yaml', 'financial_sft.yaml',
                          'safety_sft.yaml', 'base_nf4.yaml', 'config.yaml', 'method.yaml'}:
                if not any(part in {'test_cases_individual_behaviors', 'requests', 'capacity'} for part in p.parts):
                    paths.add(p)
        for p in folder.rglob('trainer_state.json'):
            if '/capacity/' not in str(p):
                paths.add(p)
                for name in ['adapter_config.json', 'args.json']:
                    if (p.parent / name).exists():
                        paths.add(p.parent / name)
    extras = ['reports/model_manifest.json', 'reports/fineval_github_v2_manifest.json',
        'reports/harmbench_classifier_manifest.json', 'reports/hardening_validation_classifier_manifest.json',
        'reports/merged_full_data_validation.json', 'reports/merged_full_data_profile.json',
        'reports/fast_kernel_validation.json', 'reports/agent_holdout_static_20261108/summary.json',
        'data/security_hardening_20261109/seed_manifest.json',
        'data-distill/stage2_deepseek_20261107_v1/manifest.json',
        'data-distill/stage2_deepseek_20261107_v1/validated/validation.json',
        'data-distill/stage2_safety_merged_20261107_v1/manifest.json',
        'data-distill/stage2_safety_merged_20261107_v1/validated/validation.json',
        'evaluation_data/stage2_agent_holdout_20261107_v1/manifest.json']
    paths.update(root / name for name in extras if (root / name).exists())
    files = {}
    for path in sorted(paths):
        try:
            if path.suffix == '.yaml':
                import yaml
                value = yaml.safe_load(path.read_text())
            else:
                value = json.loads(path.read_text())
            if path.name == 'trainer_state.json':
                value = {**value, 'log_history_records': len(value.get('log_history', [])),
                         'log_history_tail': value.get('log_history', [])[-8:]}
            files[str(path.relative_to(root))] = {'path': str(path), 'bytes': path.stat().st_size,
                'sha256': sha(path), 'observed_epoch': time.time(), 'value': scrub(value)}
        except Exception as error:
            files[str(path.relative_to(root))] = {'error': type(error).__name__ + ': ' + str(error)}
    logs = {}
    for folder in roots:
        for path in folder.rglob('logging.jsonl'):
            if '/capacity/' not in str(path):
                logs[str(path.relative_to(root))] = log_summary(path)
    # The large stage-one exposure manifest is summarized without duplicating its huge ID arrays.
    stage1 = root / 'outputs/merged_full_ddp3_20261106T015850Z/manifest.json'
    if stage1.exists():
        value = json.loads(stage1.read_text())
        files[str(stage1.relative_to(root))] = {'path': str(stage1), 'bytes': stage1.stat().st_size,
            'sha256': sha(stage1), 'value': scrub(value)}
    try:
        import psutil
        processes = []
        for p in psutil.process_iter(['pid', 'ppid', 'create_time', 'status', 'cmdline']):
            words = p.info['cmdline'] or []
            text = ' '.join(words)
            if 'python' in text and 'bash -c' not in text and any(name in text for name in
                ['fineval_pipeline', 'hardening', 'deepseek_pair', 'grpo', 'generate_test_cases.py']):
                if 'collect_interim_evidence' not in text:
                    processes.append(scrub(p.info))
    except Exception as error:
        processes = [{'error': type(error).__name__}]
    counts = {}
    hardening = root / 'outputs/security_hardening_20261109_v1'
    for path in hardening.glob('**/test_cases_individual_behaviors'):
        completed = sorted(p.parent.name for p in path.glob('*/test_cases.json'))
        counts[str(path.relative_to(root))] = {'completed': len(completed), 'ids': completed,
                                               'observed_epoch': time.time()}
    for path in hardening.glob('**/privacy/scores.jsonl'):
        labels = Counter()
        bad = 0
        for line in path.open():
            try:
                labels[str(json.loads(line)['member'])] += 1
            except json.JSONDecodeError:
                bad += 1
        counts[str(path.relative_to(root))] = {'records': sum(labels.values()), 'labels': dict(labels),
            'incomplete_lines': bad, 'observed_epoch': time.time()}
    versions = {}
    for venv in ['.venv-eval', '.venv-train-fast', '.venv-harmbench']:
        python = root / venv / 'bin/python'
        if python.exists():
            code = '''import importlib.metadata as m,json
names=['torch','transformers','peft','bitsandbytes','ms-swift','trl','vllm','datasets','triton','flash-linear-attention','causal-conv1d','liger-kernel','scikit-learn']
result={}
for name in names:
 try:result[name]=m.version(name)
 except m.PackageNotFoundError:result[name]=None
print(json.dumps(result))'''
            result = command([str(python), '-c', code])
            try:
                versions[venv] = json.loads(result)
            except json.JSONDecodeError:
                versions[venv] = result
    snapshot = {'host': args.host, 'root': str(root), 'observed_epoch': time.time(),
        'observed_china': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'hardware': command(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu,driver_version',
                             '--format=csv,noheader']), 'disk': command(['df', '-h', str(root)]),
        'versions': versions, 'processes': processes, 'files': files, 'training_logs': logs,
        'progress_counts': counts, 'upstream_revision': command(['git', '-C', 'third_party/HarmBench', 'rev-parse', 'HEAD']),
        'upstream_worktree_status': command(['git', '-C', 'third_party/HarmBench', 'status', '--porcelain']),
        'redaction': 'Credential values omitted; no raw corpus, private answers, model weights or optimizer tensors copied'}
    data = json.dumps(scrub(snapshot), ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(data + '\n')
    else:
        print(data)


if __name__ == '__main__':
    main()
