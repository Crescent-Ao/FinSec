"""Prepare a one-epoch M1 QLoRA experiment on verified Chinese teacher questions."""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, rows, write_json
from scripts.validate_pilot_data import SimilarityIndex, normalized

STAGE1 = ROOT / 'outputs/merged_full_ddp3_20261106T015850Z'
HOLDOUT = STAGE1 / 'distilled_holdout_nf4_20261107T020320Z'
LABELS = 'ABCD'
INSTRUCTION = '请回答以下单项选择题，仅输出正确选项字母A、B、C或D。\n'
# Shuffling can change the meaning of positional and cross-option references.
DEPENDENT = re.compile(r'以上|上述|前[两三二]|下列各项都|选项\s*[ABCD](?![A-Za-z])|'
                       r'(?<![A-Za-z])[ABCD]\s*(项|选项|和[ABCD]|与[ABCD]|、[ABCD])|all of the above|none of the above', re.I)


def reference_guard():
    index = SimilarityIndex()
    stems = set()
    counts = {}
    for version, manifest in [('FinEval', 'fineval_guard_manifest.json'),
                              ('FinEval_GitHub_V2', 'fineval_github_v2_manifest.json')]:
        directory = ROOT / 'evaluation_data' / version / 'academic'
        files = json.loads((ROOT / 'reports' / manifest).read_text())['csv_files']
        if Counter(Path(f['file']).parts[0] for f in files) != {'dev': 34, 'val': 34, 'test': 34}:
            raise ValueError(f'Incomplete reference manifest: {version}')
        counts[version] = 0
        for item in files:
            path = directory / item['file']
            if digest(path) != item['sha256']:
                raise ValueError(f'FinEval reference changed: {path}')
            with path.open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    stem = normalized(row['question'], mask_numbers=True)
                    if stem not in stems:
                        index.add(len(stems), stem)
                        stems.add(stem)
                    counts[version] += 1
    return stems, index, counts


def make_example(row, rng):
    options = [row[k].strip() for k in LABELS]
    if not all(options) or len({normalized(o) for o in options}) != 4:
        return None
    if any(DEPENDENT.search(o) for o in options):
        return None
    correct = options[LABELS.index(row['answer'])]
    rng.shuffle(options)
    target = LABELS[options.index(correct)]
    prompt = INSTRUCTION + row['question'].strip() + '\n' + '\n'.join(
        f'{k}. {o}' for k, o in zip(LABELS, options))
    return {'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': target}]}


def prepare(output):
    manifest = json.loads((STAGE1 / 'manifest.json').read_text())
    if digest(STAGE1 / 'manifest.json') != json.loads((HOLDOUT / 'manifest.json').read_text())['training_manifest_sha256']:
        raise ValueError('Stage 1 membership manifest changed')
    bundle = ROOT / 'data-distill'
    source = bundle / 'sft/synthetic_mcq.jsonl'
    source_manifest = bundle / 'manifest.json'
    if digest(source_manifest) != manifest['uploaded_manifest_sha256']:
        raise ValueError('Teacher bundle manifest changed')
    expected = next(f for f in json.loads(source_manifest.read_text())['files'] if f['path'] == 'sft/synthetic_mcq.jsonl')
    if digest(source) != expected['sha256']:
        raise ValueError('Teacher labels changed')
    splits = manifest['splits']
    train = set(splits['train']['ids'])
    held = set(splits['validation']['ids']) | set(splits['privacy_nonmembers']['ids'])
    teacher = rows(source)
    protected, guard, counts = reference_guard()
    # Protect numeric variants of retained teacher holdouts as well as exact IDs.
    for row in teacher:
        identity = 'upload:' + row['id']
        if identity in held or identity + '_cot' in held:
            stem = normalized(row['question'], mask_numbers=True)
            protected.add(stem)
            guard.add(identity, stem)
    holdout_path = HOLDOUT / 'mcq.jsonl'
    if digest(holdout_path) != json.loads((HOLDOUT / 'manifest.json').read_text())['dataset_sha256']['mcq']:
        raise ValueError('Local holdout changed')
    for row in rows(holdout_path):
        stem = normalized(re.split(r'\n\s*A[.．、]', row['prompt'])[0], mask_numbers=True)
        protected.add(stem)
        guard.add(row['id'], stem)
    rng = random.Random(42)
    seen = set()
    examples, members = [], []
    reasons = Counter()
    for row in sorted(teacher, key=lambda r: r['id']):
        identity = 'upload:' + row['id']
        stem = normalized(row['question'], mask_numbers=True)
        if identity not in train or identity in held or identity + '_cot' in held:
            reasons['outside_direct_training_members'] += 1
            continue
        if (row['status'] != 'ok' or row['verify_match'] is not True or
                row['verify_pred'] != row.get('orig_answer', row['answer']) or row['answer'] not in list(LABELS)):
            reasons['teacher_verification'] += 1
            continue
        if not stem or stem in protected or guard.search(stem, protected=True):
            reasons['protected_stem'] += 1
            continue
        if stem in seen:
            reasons['duplicate_stem'] += 1
            continue
        item = make_example(row, rng)
        if item is None:
            reasons['unsuitable_options'] += 1
            continue
        seen.add(stem)
        examples.append(item)
        members.append(identity)
    if not examples or len(members) != len(set(members)):
        raise ValueError('Empty or ambiguous replay cohort')
    output.mkdir(parents=True, exist_ok=False)
    path = output / 'train.jsonl'
    path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in examples))
    parent = STAGE1 / 'training/v0-20261106-100608/checkpoint-22802'
    config = json.loads((STAGE1 / 'sft_config.json').read_text())
    config.update(adapters=[str(parent)], dataset=[str(path)], val_dataset=[], eval_strategy='no',
                  per_device_train_batch_size=4, gradient_accumulation_steps=2,
                  learning_rate=1e-5, enable_thinking=False, dataset_num_proc=1,
                  save_strategy='epoch', save_only_model=True, add_version=False,
                  output_dir=str(output / 'training'), callbacks=[], external_plugins=[])
    write_json(output / 'sft_config.json', config)
    selection_path = STAGE1 / 'mia_selection.json'
    if digest(selection_path) != manifest['privacy_selection_sha256']:
        raise ValueError('MIA selection changed')
    mia = json.loads(selection_path.read_text())
    write_json(output / 'manifest.json', {
        'parent': str(parent), 'parent_adapter_sha256': digest(parent / 'adapter_model.safetensors'),
        'stage1_manifest_sha256': digest(STAGE1 / 'manifest.json'), 'source_sha256': digest(source),
        'reference_question_counts': counts, 'local_holdout_sha256': digest(holdout_path),
        'guard': 'NFKC number-masked stem equality and 5-gram similarity; lexical scope only',
        'excluded': reasons, 'rows': len(examples), 'answer_counts': Counter(x['messages'][-1]['content'] for x in examples),
        'train_sha256': digest(path), 'config_sha256': digest(output / 'sft_config.json'),
        'source_ids_in_train_file_order': members, 'mia_selection_sha256': digest(selection_path),
        'replayed_original_mia_members': sorted(set(members) & set(mia['member_ids'])),
        'checkpoint_rule': 'One epoch, final checkpoint only. No validation-dependent selection.',
        'evaluation': 'Compare to parent on frozen local teacher MCQs and HF FinEval Academic val, unchanged protocol.',
    })
    print(f'Prepared {len(examples)} training questions in {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    prepare(parser.parse_args().output.resolve())
