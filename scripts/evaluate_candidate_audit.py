"""Prepare one FinSec SFT branch and measure source-bound review on frozen files."""
import argparse
import ast
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline import candidate_audit as audit
from fineval_pipeline.core import Backend, append, bind, digest, model_identity, rows, write_json
from scripts.prepare_finance_choice_replay import STAGE1

POOL = ROOT / 'data-distill/stage2_safety_merged_20261107_v1/validated'
TEST = audit.KNOWLEDGE.parent / 'cases.jsonl'
PARENT = audit.FINSEC
CONFIG = STAGE1 / 'sft_config.json'


def corpus(split):
    if split == 'test':
        if digest(TEST) != json.loads((TEST.parent / 'manifest.json').read_text())['cases_sha256']:
            raise ValueError('Changed frozen test set')
        return rows(TEST)
    cases = []
    for row in rows(POOL / f'grpo_{split}.jsonl'):
        if row['split'] != split:
            raise ValueError('Split mismatch')
        truth = row['private_ground_truth']
        for file in truth['files']:
            cases.append({'id': row['id'] + ':' + file['path'], 'family': row['family_id'],
                          'file': file['path'], 'code': file['code'],
                          'expected': [f for f in truth['findings'] if f['file'] == file['path']]})
    return cases


def skeleton(case):
    # Conservative Python clone filter: ignore identifiers, literals and comments.
    if Path(case['file']).suffix == '.py':
        tree = ast.parse(case['code'])
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                node.value = type(node.value).__name__
            for key in ('id', 'arg', 'name', 'asname'):
                if isinstance(getattr(node, key, None), str):
                    setattr(node, key, '_')
        normalized = ast.dump(tree, include_attributes=False)
    else:
        normalized = re.sub(r'\s+', '', case['code'])
    return hashlib.sha256(normalized.encode()).hexdigest()


def prepare(run):
    rules = audit.load_rules()
    rng = random.Random(42)
    training = corpus('train')
    held = corpus('validation') + corpus('test')
    families = {c['family'] for c in held}
    blocked = {skeleton(c) for c in held}
    nonmembers = STAGE1 / 'privacy_nonmembers.records.jsonl'
    with (STAGE1 / 'manifest.json').open() as stream:
        expected = json.load(stream)['splits']['privacy_nonmembers']['source_sha256']
    if digest(nonmembers) != expected:
        raise ValueError('Privacy holdout changed')
    private = '\0'.join(''.join(m['content'].split()) for r in rows(nonmembers) for m in r['messages'])
    rng.shuffle(training)
    groups = defaultdict(list)
    excluded = Counter()
    for case in training:
        if case['family'] in families:
            raise ValueError('Training and held-out families overlap')
        shape = skeleton(case)
        if shape in blocked:
            excluded['heldout_or_duplicate_structure'] += 1
            continue
        code = case['code']
        if ''.join(code.split()) in private:
            excluded['privacy_overlap'] += 1
            continue
        truth = {(f['rule_id'], f['line']) for f in case['expected']}
        if any(f['evidence'].strip() != code.splitlines()[f['line']-1].strip() for f in case['expected']):
            raise ValueError('Bad training evidence')
        blocked.add(shape)
        for rule, line in audit.retrieve(code, case['file'], rules):
            positive = (rule, line) in truth
            groups[rule, positive].append((case, rule, line, positive))
    # Round robin across rule/outcome strata; cap the influence of each family.
    queues = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        queues.append(deque(groups[key]))
    examples, provenance = [], []
    counts = Counter()
    while any(queues) and len(examples) < 512:
        for queue in queues:
            if not queue or len(examples) == 512:
                continue
            case, rule, line, positive = queue.popleft()
            if counts[case['family']] >= 4:
                continue
            counts[case['family']] += 1
            reverse = bool(rng.getrandbits(1))
            question = audit.prompt(case['code'], rules[rule], line, reverse)
            answer = 'A' if positive != reverse else 'B'
            examples.append({'messages': [{'role': 'user', 'content': question},
                                          {'role': 'assistant', 'content': answer}]})
            provenance.append({'id': case['id'], 'family': case['family'], 'rule': rule, 'line': line,
                               'positive': positive, 'reverse': reverse})
    if not examples:
        raise ValueError('Empty training set')
    run.mkdir(parents=True, exist_ok=False)
    data = run / 'train.jsonl'
    data.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in examples))
    config = json.loads(CONFIG.read_text())
    config.update(adapters=[str(PARENT)], dataset=[str(data)], val_dataset=[], eval_strategy='no',
                  per_device_train_batch_size=4, gradient_accumulation_steps=2, learning_rate=5e-6,
                  enable_thinking=False, dataset_num_proc=1, save_strategy='epoch', save_only_model=True,
                  add_version=False, output_dir=str(run / 'training'), callbacks=[], external_plugins=[])
    write_json(run / 'sft_config.json', config)
    write_json(run / 'manifest.json', {'rows': len(examples), 'families': len(counts), 'excluded': excluded,
        'positives': sum(p['positive'] for p in provenance), 'parent_weights_sha256': digest(PARENT/'adapter_model.safetensors'),
        'source_sha256': digest(POOL / 'grpo_train.jsonl'), 'validation_sha256': digest(POOL / 'grpo_validation.jsonl'),
        'test_sha256': digest(TEST), 'rules_sha256': digest(audit.KNOWLEDGE), 'nonmembers_sha256': expected,
        'train_sha256': digest(data), 'config_sha256': digest(run / 'sft_config.json'),
        'review_code_sha256': digest(audit.__file__), 'experiment_code_sha256': digest(__file__),
        'protocol': 'Fixed parent and final one-epoch candidate. Two option orders, zero average margin threshold. '
                    'Synthetic labels; omitted candidates treated as negatives. Published Pi is a separate protocol.',
        'training_examples': provenance})
    print(len(examples), 'training decisions from', len(counts), 'families', flush=True)


def score(run, adapter, split, role):
    manifest = json.loads((run / 'manifest.json').read_text())
    data = TEST if split == 'test' else POOL / 'grpo_validation.jsonl'
    for path, key in [(data, split+'_sha256'), (audit.KNOWLEDGE, 'rules_sha256'),
                      (audit.__file__, 'review_code_sha256'), (__file__, 'experiment_code_sha256')]:
        if digest(path) != manifest[key]:
            raise ValueError(f'Changed experiment input: {path}')
    cases = corpus(split)
    spec = {'path': str(audit.BASE), 'adapter': str(adapter), 'precision': 'nf4'}
    identity = model_identity(spec)
    rules = audit.load_rules()
    out = run / role / split
    run_id = bind(out, {'model': identity, 'manifest': digest(run / 'manifest.json'), 'split': split,
                        'data': digest(data), 'protocol': 'two-order-local-evidence-review-v1'})
    path = out / 'predictions.jsonl'
    records = rows(path) if path.exists() else []
    done = {r['id']: r for r in records}
    case_ids = {c['id'] for c in cases}
    if (len(case_ids) != len(cases) or len(done) != len(records) or not done.keys() <= case_ids or
            any(r['fingerprint'] != run_id for r in records)):
        raise ValueError('Invalid saved review records')
    backend = Backend(spec)
    for case in cases:
        if case['id'] not in done:
            start = time.monotonic()
            result = audit.review(case['code'], case['file'], rules, backend)
            record = dict(result, id=case['id'], fingerprint=run_id, seconds=time.monotonic()-start)
            append(path, record)
            done[case['id']] = record
    counts = Counter()
    for case in cases:
        record = done[case['id']]
        truth = {(f['rule_id'], f['line']) for f in case['expected']}
        found = {(f['rule_id'], f['line']) for f in record['findings']}
        candidates = {(d['rule_id'], d['line']) for d in record['decisions']}
        counts.update(tp=len(found & truth), fp=len(found-truth), fn=len(truth-found),
                      exact=int(found==truth), benign=int(not truth), benign_fp=int(not truth and bool(found)),
                      retrieved_truth=len(candidates & truth), retrieved=len(candidates),
                      model_forwards=record['model_forwards'])
    tp, fp, fn = (counts[k] for k in ('tp','fp','fn'))
    summary = dict(counts, cases=len(cases), precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
                   f1=2*tp/max(1,2*tp+fp+fn), model_identity=identity, fingerprint=run_id,
                   external_model_calls=0, inference_seconds=sum(r['seconds'] for r in done.values()))
    write_json(out / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('mode', choices=['prepare','parent','candidate'])
    parser.add_argument('--splits', nargs='+', choices=['validation','test'], default=['validation','test'])
    args = parser.parse_args()
    run = args.run.resolve()
    if args.mode == 'prepare':
        prepare(run)
    else:
        parent_sha = json.loads((run/'manifest.json').read_text())['parent_weights_sha256']
        if digest(PARENT/'adapter_model.safetensors') != parent_sha:
            raise ValueError('FinSec parent changed')
        adapter = PARENT
        if args.mode == 'candidate':
            state_path, = (run/'training').glob('checkpoint-*/trainer_state.json')
            state = json.loads(state_path.read_text())
            adapter = state_path.parent
            if state['epoch'] != 1 or state['global_step'] != state['max_steps'] or digest(adapter/'adapter_model.safetensors') == parent_sha:
                raise ValueError('Expected updated final adapter')
        for split in args.splits:
            score(run, adapter, split, args.mode)
