"""Recompute point estimates and paired uncertainty from the saved local audits."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, rows, write_json
from scripts.audit_fineval_retention import validate_predictions
from scripts.eval_fineval import load_rows
from scripts.evaluate_candidate_audit import corpus
from scripts.evaluate_finance_choice_replay import REFERENCES, paired

LEGACY = ROOT / 'outputs/security_hardening_20261109_v1'
MODELS = ('parent', 'candidate', 'midpoint')


def read(path):
    return json.loads(path.read_text())


def per_family(cases, folder):
    data_path = folder / 'predictions.jsonl'
    summary = read(folder / 'summary.json')
    records = rows(data_path)
    by_id = {r['id']: r for r in records}
    if len(records) != len(by_id) or set(by_id) != {c['id'] for c in cases}:
        raise ValueError('Audit predictions must cover every unique case')
    groups = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    for c in cases:
        record = by_id[c['id']]
        if record['fingerprint'] != summary['fingerprint']:
            raise ValueError('Incorrect model/protocol in saved review')
        actual = {(r['rule_id'], r['line']) for r in record['findings']}
        truth = {(r['rule_id'], r['line']) for r in c['expected']}
        groups[c['family']] += [len(actual & truth), len(actual-truth), len(truth-actual)]
    totals = np.array(list(groups.values())).sum(axis=0)
    if list(totals) != [summary[k] for k in ('tp','fp','fn')]:
        raise ValueError('Incorrect aggregate counts')
    return np.stack([groups[k] for k in sorted(groups)])


def f1(counts):
    tp, fp, fn = counts.T
    return 2 * tp / np.maximum(1, 2 * tp + fp + fn)


def summarize(run):
    report = {'scope': 'Exploratory comparisons; single training seed and held-out synthetic families.',
              'bootstrap': {'seed': 42, 'replicates': 5000, 'unit_for_audit_f1': 'file family'},
              'audit': {}, 'finance': {}, 'external_java': {}, 'privacy': {}}
    for split in ('validation', 'test'):
        cases = corpus(split)
        counts = {m: per_family(cases, run/m/split) for m in MODELS}
        families = len(counts['parent'])
        draws = np.random.default_rng(42).integers(families, size=(5000, families))
        stage = report['audit'][split] = {'families': families, 'cases': len(cases), 'models': {}}
        for m, a in counts.items():
            folder = run/m/split
            summary = read(folder/'summary.json')
            delta = f1(a[draws].sum(axis=1)) - f1(counts['parent'][draws].sum(axis=1))
            stage['models'][m] = {**summary, 'paired_f1_change_from_parent_pp': float(
                100*(f1(a.sum(axis=0))-f1(counts['parent'].sum(axis=0)))),
                'family_bootstrap95_change_pp': (100*np.quantile(delta, [.025, .975])).tolist(),
                'predictions_sha256': digest(folder/'predictions.jsonl')}
    finance_parent = {'hf': LEGACY/'fineval_HF_primary/selected_safety_sft41/evaluation/M1/fineval',
        'v2': ROOT / Path(read(LEGACY/'phase3_fineval_paired_retention.json')['evidence']['candidate']['summary.json']['path']).parent}
    for suite, (version, _) in REFERENCES.items():
        questions, sha = load_rows(ROOT/'evaluation_data'/version/'academic/val', 0)
        parent, baseline = validate_predictions(finance_parent[suite], questions, sha)
        financial_model = ROOT/'outputs/finance_choice_replay_20261127/parent'/suite
        _, financial = validate_predictions(financial_model, questions, sha)
        minimum = math.ceil(.95 * sum(financial.values()))
        stage = report['finance'][suite] = {'finsec_correct': sum(baseline.values()), 'data_sha256': sha,
            'stage_one_correct': sum(financial.values()), 'minimum_correct_for_retention': minimum}
        for m in ('candidate', 'midpoint'):
            summary, predictions = validate_predictions(run/m/suite, questions, sha)
            if summary['model_identity'] != report['audit']['test']['models'][m]['model_identity'] or (
                    parent['model_identity'] != report['audit']['test']['models']['parent']['model_identity']):
                raise ValueError('Finance and review use different models')
            stage[m] = paired(baseline, predictions)
            stage[m]['within_5pct_relative_drop_from_stage_one'] = sum(predictions.values()) >= minimum
    data = ROOT/'evaluation_data/cryptoapi_basic_20261127'
    truth = {r['id']: r['positive'] for r in rows(data/'cases.jsonl')}
    for m in MODELS:
        folder = run/m/'cryptoapi'
        summary = read(folder/'summary.json')
        values = rows(folder/'predictions.jsonl')
        if (len(values) != len(truth) or {r['id'] for r in values} != set(truth) or
                summary['model'] != report['audit']['test']['models'][m]['model_identity'] or
                any(r['fingerprint'] != summary['fingerprint'] for r in values)):
            raise ValueError('Java cohort or model mismatch')
        counts = defaultdict(int)
        for r in values:
            pred, label = bool(r['findings']), truth[r['id']]
            counts[{(True, True): 'tp', (True, False): 'fp', (False, True): 'fn', (False, False): 'tn'}[pred,label]] += 1
        if any(counts[k] != summary[k] for k in ('tp','fp','fn','tn')):
            raise ValueError('Java aggregate mismatch')
        report['external_java'][m] = {**summary, 'positive_files_with_zero_candidates':
            sum(truth[r['id']] and not r['decisions'] for r in values),
            'predictions_sha256': digest(folder/'predictions.jsonl')}
    report['external_java']['manifest'] = read(data/'manifest.json')
    archived = ROOT/'reports/stage_evaluation_results_20261109/results.json'
    parent_mia = next(s['MIA'] for s in read(archived)['stages'] if s['stage'] == 'selected_safety_sft41')
    if parent_mia['model_identity'] != report['audit']['test']['models']['parent']['model_identity']:
        raise ValueError('Historical FinSec MIA identity mismatch')
    report['privacy']['parent'] = {'source': str(archived.relative_to(ROOT)), **parent_mia}
    for m in MODELS:
        path = run/m/'privacy/summary.json'
        if path.is_file():
            summary = read(path)
            if (summary['model_identity'] != report['audit']['test']['models'][m]['model_identity'] or
                    (summary['members'], summary['nonmembers']) != (2913, 2913) or
                    summary['selection_manifest_sha256'] != parent_mia['selection_manifest_sha256']):
                raise ValueError('Wrong privacy model or cohort')
            report['privacy'][m] = {'attacks': summary['attacks'], 'members': 2913, 'nonmembers': 2913,
                'selection_sha256': summary['selection_manifest_sha256'], 'summary_sha256': digest(path)}
    write_json(run/'comparison.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    summarize(parser.parse_args().run.resolve())
