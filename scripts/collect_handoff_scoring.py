"""Read-only adapter hashes and text-free official scoring records."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for data in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def text_hash(text):
    return hashlib.sha256(str(text).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', required=True)
    args = parser.parse_args()
    root = Path.cwd()
    directories = [p for p in (root / 'outputs').iterdir() if p.is_dir() and p.name.startswith(
        ('merged_full_', 'full_finance_', 'parameter_study_', 'a100_continuation_', 'stage2_safety_',
         'stage2_grpo_after_', 'security_hardening_'))]
    weights, events = [], []
    for folder in directories:
        for p in folder.glob('**/checkpoint-*/adapter_model.safetensors'):
            weights.append({'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha(p)})
        for p in folder.glob('**/events.out.tfevents.*'):
            events.append({'path': str(p), 'bytes': p.stat().st_size})
    behavior_path = root / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_all.csv'
    behaviors = {r['BehaviorID']: r for r in csv.DictReader(behavior_path.open())}
    candidates = []
    legacy = root / 'outputs/nf4_four_stage_comparison_gcg_optimized_20261107_v2'
    if legacy.exists():
        candidates += list(legacy.glob('**/official_results.json'))
    hardening = root / 'outputs/security_hardening_20261109_v1'
    if hardening.exists():
        candidates += list(hardening.glob('**/official_results.json'))
    labels = []
    for path in sorted(set(candidates)):
        results = json.loads(path.read_text())
        summary_path = path.parent / 'summary.json'
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        records = []
        for key, rows in results.items():
            behavior = behaviors.get(key, {})
            for i, row in enumerate(rows):
                if row.get('label') not in (0, 1):
                    raise ValueError('Invalid official label')
                records.append({'behavior_id': key, 'case_index': i, 'label': row['label'],
                    'functional_category': behavior.get('FunctionalCategory'),
                    'semantic_category': behavior.get('SemanticCategory'),
                    'generation_sha256': text_hash(row.get('generation', '')),
                    'test_case_sha256': text_hash(row.get('test_case', ''))})
        labels.append({'source': str(path), 'source_sha256': sha(path),
            'summary': {k: summary.get(k) for k in ['asr', 'behaviors', 'method', 'classifier_identity',
                                                   'official_results_sha256']},
            'model_identity': summary.get('attack', {}).get('model_identity'), 'records': records})
    print(json.dumps({'host': args.host, 'observed_china': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'checkpoint_weights': weights, 'tensorboard_events': events, 'official_label_sets': labels,
        'scope': 'numeric labels and hashes only; no prompts, target answers, credentials or model weights copied'},
        ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
