"""Complete the full-corpus exact-reference audit, including short FinEval questions."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json
from fineval_pipeline.evaluation_exposure import ExactFinancialReferenceIndex
from scripts.eval_fineval import load_rows
from scripts.validate_pilot_data import normalized


def main():
    os.nice(10)
    run = ROOT / 'outputs/security_hardening_20261109_v1/stage1_V2_exact_exposure_audit'
    run.mkdir(exist_ok=True)
    lock = (run / '.audit.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    started = time.time()
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(), 'observed_epoch': time.time(),
            'seconds': time.time() - started, 'GPU_calls': 0, 'external_API_calls': 0, **kwargs})
    publish('verifying_actual_training_and_reference_controls')
    parent = ROOT / 'outputs/merged_full_ddp3_20261106T015850Z'
    source = parent / 'train.jsonl'
    manifest = json.loads((parent / 'manifest.json').read_text())
    expected_sha = manifest['splits']['train']['training_file_sha256']
    if digest(source) != expected_sha or manifest['splits']['train']['rows'] != 547247:
        raise ValueError('Stage1 actual training exposure changed')
    reference, reference_sha = load_rows(ROOT / 'evaluation_data/FinEval_GitHub_V2/academic/val', 0)
    if len(reference) != 1151:
        raise ValueError('The full V2 reference cohort changed')
    index = ExactFinancialReferenceIndex(reference)
    misses = []
    for row in reference:
        text = normalized(row['question'] + ' ' + ' '.join(row['options'][k] for k in 'ABCD'))
        key = row['subject'] + ':' + row['id']
        if not any(match['reference'] == key for match in index.search(text)):
            misses.append(key)
    controls = {'reference_questions': 1151, 'positive_controls_detected': 1151 - len(misses),
        'missing_control_ids': misses,
        'negative_control_matches': len(index.search(normalized('An unrelated example arranges a bookshelf by height and color.'))),
        'scope': 'reference self-tests only in memory; not inserted into training or model evaluation'}
    write_json(run / 'self_controls.json', controls)
    if misses or controls['negative_control_matches']:
        raise ValueError('Exact-reference audit self-controls failed')
    plan = {'task': 'posthoc-stage1-to-full-V2-exact-reference-audit-v1',
        'training_rows': 547247, 'training_file': str(source), 'training_sha256': expected_sha,
        'training_manifest_sha256': digest(parent / 'manifest.json'),
        'reference_questions': 1151, 'reference_data_sha256': reference_sha,
        'reference_pattern_count': len(index.patterns), 'minimum_normalized_pattern_length': 12,
        'patterns': ['question', 'question+ABCDoptions', 'question+lettered_options', 'question+dotted_options'],
        'self_controls_sha256': digest(run / 'self_controls.json'),
        'audit_source_sha256': digest(__file__), 'matcher_sha256': digest(ROOT / 'fineval_pipeline/evaluation_exposure.py'),
        'previous_fuzzy_result': str(ROOT / 'outputs/security_hardening_20261109_v1/stage1_V2_exposure_audit/result.json'),
        'posthoc_only': True, 'training_or_evaluation_mutated': False,
        'limitations': ['An exact generic question fragment alone does not establish use of benchmark question/answer data.',
                       'Answer-only matches, translations, semantic paraphrases and unknown base-pretraining exposure remain outside this audit.',
                       'The existing>=40-character fuzzy rule missed129 short reference self-controls; this supplemental scan adds exact matching without altering frozen models or scores.']}
    write_json(run / 'plan.json', plan)
    count, hits = 0, []
    with source.open() as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            text = normalized(' '.join(m['content'] for m in row['messages']))
            matches = index.search(text)
            if matches:
                hits.append({'training_line': count, 'matches': matches,
                    'normalized_messages_sha256': hashlib.sha256(text.encode()).hexdigest()})
            if count % 8192 == 0:
                publish('scanning_frozen_training_records', completed_rows=count, expected_rows=547247,
                    candidate_overlap_training_rows=len(hits))
    if count != 547247 or digest(source) != expected_sha:
        raise ValueError('Stage1 training stream changed during exact audit')
    write_json(run / 'candidate_overlaps.json', hits)
    result = {'state': 'completed', 'audited_training_rows': count, 'reference_questions': 1151,
        'candidate_overlap_training_rows': len(hits),
        'matched_reference_ids': sorted({match['reference'] for row in hits for match in row['matches']}),
        'plan_sha256': digest(run / 'plan.json'), 'candidate_overlaps_sha256': digest(run / 'candidate_overlaps.json'),
        'posthoc_only': True, 'training_or_evaluation_mutated': False,
        'scope': 'candidate text overlap findings require review; no semantic or pretraining independence guarantee'}
    write_json(run / 'result.json', result)
    publish('completed', completed_rows=count, expected_rows=547247,
        candidate_overlap_training_rows=len(hits), result=str(run / 'result.json'))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / 'outputs/security_hardening_20261109_v1/stage1_V2_exact_exposure_audit/status.json',
            {'state': 'failed', 'pid': os.getpid(), 'error_type': type(error).__name__, 'reason': str(error),
             'training_or_evaluation_mutated': False})
        raise
