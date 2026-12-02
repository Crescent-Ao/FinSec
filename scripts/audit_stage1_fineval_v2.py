"""Post-hoc lexical exposure audit of the actual frozen stage1 input against V2 val.

Read-only, two low-priority CPU workers; never edits a dataset, model or score.
Does not imply that this audit existed before the original training run.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json
from scripts.eval_fineval import load_rows
from scripts.validate_pilot_data import load_fineval, normalized

INDEX = None


def initialize():
    global INDEX
    os.nice(10)
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    INDEX, count = load_fineval(ROOT / 'evaluation_data/FinEval_GitHub_V2/academic/val')
    if count != 1151:
        raise ValueError('V2 lexical index is not the full1151 validation questions')


def scan_batch(batch):
    hits = []
    for line_number, row in batch:
        text = normalized(' '.join(message['content'] for message in row['messages']))
        matches = INDEX.search(text, protected=True)
        if matches:
            hits.append({'training_line': line_number, 'matches': matches,
                         'normalized_messages_sha256': hashlib.sha256(text.encode()).hexdigest()})
    return {'rows': len(batch), 'hits': hits}


def batches(path, size=64):
    current = []
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError('Blank line in the frozen stage1 training file')
            current.append((number, json.loads(line)))
            if len(current) == size:
                yield current
                current = []
    if current:
        yield current


def main():
    import concurrent.futures
    from collections import deque
    run = ROOT / 'outputs/security_hardening_20261109_v1/stage1_V2_exposure_audit'
    run.mkdir(exist_ok=True)
    lock = (run / '.audit.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    started = time.time()
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'observed_epoch': time.time(), 'seconds': time.time() - started,
            'GPU_calls': 0, 'external_API_calls': 0, **kwargs})
    publish('verifying_actual_stage1_training_input')
    parent = ROOT / 'outputs/merged_full_ddp3_20261106T015850Z'
    source = parent / 'train.jsonl'
    manifest = json.loads((parent / 'manifest.json').read_text())
    training_sha = digest(source)
    if manifest['splits']['train']['training_file_sha256'] != training_sha:
        raise ValueError('Actual stage1 training input changed')
    expected_rows = manifest['splits']['train']['rows']
    if expected_rows != 547247:
        raise ValueError('This audit requires the original complete stage1 corpus')
    eval_rows, eval_sha = load_rows(ROOT / 'evaluation_data/FinEval_GitHub_V2/academic/val', 0)
    if len(eval_rows) != 1151:
        raise ValueError('V2 evaluation dataset changed')
    plan = {'task': 'posthoc-stage1-to-full-FinEval-GitHubV2-val-lexical-audit-v1',
        'actual_training_file': str(source), 'training_rows': expected_rows,
        'training_sha256': training_sha, 'actual_stage1_manifest_sha256': digest(parent / 'manifest.json'),
        'FinEval_val_rows': 1151, 'FinEval_data_sha256': eval_sha,
        'matching_source_sha256': digest(ROOT / 'scripts/validate_pilot_data.py'),
        'audit_source_sha256': digest(__file__), 'question_and_options_index_entries': 2302,
        'matching': 'NFKC normalized character5-gram Jaccard>=.85 or overlap/min-set>=.94; shorter text>=40 chars',
        'workers': 2, 'worker_nice_increment': 10,
        'posthoc_only': True, 'training_or_evaluation_mutated': False,
        'limitations': ['Lexical similarity can flag related explanations, not necessarily leaked question-answer pairs.',
                       'Semantic translations, paraphrases, short questions and unknown base-pretraining data are not fully covered.',
                       'Audit performed after model training; cannot be described as pre-training decontamination.',
                       'All1151 official evaluation rows and frozen training data remain unchanged regardless of findings.']}
    write_json(run / 'plan.json', plan)
    count, hits, worker_pids = 0, [], []
    pending = deque()
    iterator = iter(batches(source))
    publish('scanning_frozen_training_records', completed_rows=0, expected_rows=expected_rows)
    # Bound in-flight JSON batches instead of eagerly materializing the1.5GB corpus.
    with ProcessPoolExecutor(max_workers=2, initializer=initialize) as pool:
        for _ in range(4):
            batch = next(iterator, None)
            if batch is not None:
                pending.append(pool.submit(scan_batch, batch))
        worker_pids = list(pool._processes)
        while pending:
            future = pending[0]
            try:
                result = future.result(timeout=10)
            except concurrent.futures.TimeoutError:
                publish('scanning_frozen_training_records', completed_rows=count, expected_rows=expected_rows,
                    candidate_overlap_training_rows=len(hits), worker_pids=worker_pids)
                continue
            pending.popleft()
            count += result['rows']
            hits.extend(result['hits'])
            batch = next(iterator, None)
            if batch is not None:
                pending.append(pool.submit(scan_batch, batch))
            if count % 1024 == 0 or count == expected_rows:
                publish('scanning_frozen_training_records', completed_rows=count, expected_rows=expected_rows,
                    candidate_overlap_training_rows=len(hits), worker_pids=worker_pids)
    if count != expected_rows or digest(source) != training_sha:
        raise ValueError('The actual frozen training stream or row coverage changed during audit')
    write_json(run / 'candidate_overlaps.json', hits)
    result = {'state': 'completed', 'audited_training_rows': count, 'FinEval_val_rows': 1151,
        'candidate_overlap_training_rows': len(hits),
        'matched_reference_entries': sorted({match['reference'] for row in hits for match in row['matches']}),
        'plan_sha256': digest(run / 'plan.json'), 'candidate_overlaps_sha256': digest(run / 'candidate_overlaps.json'),
        'posthoc_only': True, 'training_or_evaluation_mutated': False,
        'clean_training_claim': False if hits else 'no matches under declared lexical thresholds; not semantic proof',
        'scope': plan['limitations']}
    write_json(run / 'result.json', result)
    publish('completed', completed_rows=count, expected_rows=expected_rows,
        candidate_overlap_training_rows=len(hits), result=str(run / 'result.json'))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / 'outputs/security_hardening_20261109_v1/stage1_V2_exposure_audit/status.json',
            {'state': 'failed', 'pid': os.getpid(), 'error_type': type(error).__name__, 'reason': str(error),
             'training_or_evaluation_mutated': False})
        raise
