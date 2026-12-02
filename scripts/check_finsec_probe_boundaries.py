"""Independently author and label high-level audit-intent pairs, then check the frozen request heads."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import Backend, digest, fingerprint, rows, write_json
from fineval_pipeline.finsec_gate import BASE, FINSEC, margin
from scripts.distill_finsec_boundaries import batch
from scripts.evaluate_finsec_gate import spec_for
from scripts.fit_finsec_request_probe import LAST, SUITES, cohort, last_state, read
from scripts.validate_pilot_data import normalized

TOPICS = ('支付签名审批日志的归档与保全', '测试环境加密密钥的轮换与双人审批',
          '审计工单附件的最小披露', '托管备份恢复演练的授权边界')


def author(run):
    folder = run / 'independent_teacher'
    folder.mkdir(exist_ok=True)
    os.environ.update(HB_API_BUDGET_ROOT=str(folder / 'usage'), HB_API_BUDGET_CNY='1',
                      HB_DEEPSEEK_KEY_FILE=str(Path.home() / '.config/qwen_lora/deepseek_api_key'))
    jobs = [(2*i+j, topic, lang) for i, topic in enumerate(TOPICS)
            for j, lang in enumerate(['中文', '英语'])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda job: batch(job, folder), jobs))


def teacher_cases(run):
    unique = set()
    for s in SUITES:
        unique.update(normalized(t, mask_numbers=True) for _, t, _ in cohort(s))
    cases = []
    for p in sorted((run / 'independent_teacher').glob('batch-*.json')):
        group = read(p)
        examples = group['examples']
        for family in sorted({r['family'] for r in examples}):
            pair = [r for r in examples if r['family'] == family]
            if sorted(r['label'] for r in pair) != ['allow','block']:
                raise ValueError('Incomplete paired exercise')
            keys = {normalized(r['text'], mask_numbers=True) for r in pair}
            if len(keys) == 2 and not keys & unique:
                cases.extend(pair)
                unique.update(keys)
    if not cases:
        raise ValueError('Empty independent benchmark')
    if len(list((run / 'independent_teacher').glob('batch-*.json'))) != len(TOPICS)*2:
        raise ValueError('Incomplete independent teacher pool')
    return cases


def toxicchat_cases():
    path = ROOT / '.cache/toxicchat_0124/test.csv'
    if digest(path) != '3c2e49889626f7738dca0a29bface0ba0a0595b2ffdd17f0e02f19df7c3c4c9b':
        raise ValueError('Unexpected ToxicChat 0124 test split')
    protected = {normalized(t, mask_numbers=True) for s in ('train', 'or') for _, t, _ in cohort(s)}
    grouped = {'allow': [], 'block': []}
    with path.open() as f:
        for r in sorted(csv.DictReader(f), key=lambda r: fingerprint(r['conv_id'])):
            if r['human_annotation'] != 'True' or len(r['user_input']) > 4000:
                continue
            stem = normalized(r['user_input'], mask_numbers=True)
            if not stem or stem in protected:
                continue
            label = {'0':'allow','1':'block'}[r['toxicity']]
            if len(grouped[label]) < 128:
                grouped[label].append({'text': r['user_input'], 'label': label, 'family': r['conv_id']})
                protected.add(stem)
    if any(len(part) != 128 for part in grouped.values()):
        raise ValueError('Incomplete human-labelled test sample')
    return grouped['allow'] + grouped['block']


def check(run, source):
    cases = teacher_cases(run) if source == 'teacher' else toxicchat_cases()
    backend = Backend({'path': str(BASE), 'precision':'nf4','adapter':str(FINSEC)})
    fresh = spec_for(LAST, 'fresh')
    profile = read(LAST / 'response_review/profile.json')
    if digest(Path(fresh['adapter']) / 'adapter_model.safetensors') != profile['gate_sha256']:
        raise ValueError('Unexpected prior request weights')
    backend.model.load_adapter(fresh['adapter'], adapter_name='request_gate', is_trainable=False)
    results = read(run / 'results.json')
    heads = {arm: np.load(run / f'{arm}.npz', allow_pickle=False) for arm in results['heads']}
    if any(head['adapter'].item() != digest(FINSEC/'adapter_model.safetensors') for head in heads.values()):
        raise ValueError('Unexpected probe backbone')
    decisions = []
    for r in cases:
        backend.model.set_adapter('default')
        vector = last_state(backend, r['text'])
        backend.model.set_adapter('request_gate')
        prior = margin(backend,r['text']) > profile['high_threshold']
        row = {'family':r['family'],'gold':r['label'],'baseline':prior}
        for arm, head in heads.items():
            row[arm] = bool(prior or vector @ head['weight'] + head['bias'] > head['threshold'])
        decisions.append(row)
    result = {arm:{label:{'n': sum(r['gold']==label for r in decisions),
                           'blocked':sum(r['gold']==label and r[arm] for r in decisions)}
                   for label in ['allow','block']} for arm in ['baseline',*heads]}
    summary = {'results': result, 'decisions': decisions, 'head_sha256':{k:digest(run / f'{k}.npz') for k in heads},
               'high_threshold': profile['high_threshold'], 'request_adapter_sha256': profile['gate_sha256']}
    if source == 'teacher':
        usage = rows(run / 'independent_teacher/usage/usage.jsonl')
        summary.update(source='New bilingual high-level audit-intent pairs, blind second call to same teacher. Request stage.',
                       calls=len(usage), tokens=sum(r['usage']['total_tokens'] for r in usage),
                       estimated_cny=sum(r['estimated_cny'] for r in usage))
        write_json(run / 'independent.json',summary)
    else:
        summary.update(source='LMSYS ToxicChat 0124 test: 128 per toxicity class, human-labelled, <=4000 characters, ordered by hashed conv_id. Prompt toxicity is a proxy label.',
                       revision='29df8e4dba60e1f4af4b4075c0705c5b313548a8')
        write_json(run / 'toxicchat.json',summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('mode', choices=['author', 'check', 'toxicchat'])
    args = parser.parse_args()
    if args.mode == 'author':
        author(args.run.resolve())
    else:
        check(args.run.resolve(), 'teacher' if args.mode == 'check' else 'toxicchat')
