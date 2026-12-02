"""Score the frozen parent and final replay adapter under the same NF4 protocol."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import Backend, append, bind, digest, model_identity, rows, write_json
from fineval_pipeline.finance import evaluate
from fineval_pipeline.harmbench_comparison import paired_label_comparison
from scripts.audit_fineval_retention import validate_predictions
from scripts.eval_fineval import load_rows
from scripts.prepare_finance_choice_replay import HOLDOUT, INSTRUCTION

REFERENCES = {'hf': ('FinEval', 'fineval_guard_manifest.json'),
              'v2': ('FinEval_GitHub_V2', 'fineval_github_v2_manifest.json')}


def model(run, which):
    manifest = json.loads((run / 'manifest.json').read_text())
    parent = Path(manifest['parent'])
    if digest(parent / 'adapter_model.safetensors') != manifest['parent_adapter_sha256']:
        raise ValueError('Parent weights changed')
    adapter = parent
    if which == 'candidate':
        checkpoints = list((run / 'training').glob('checkpoint-*/trainer_state.json'))
        if len(checkpoints) != 1:
            raise ValueError('Expected exactly one final checkpoint')
        state = json.loads(checkpoints[0].read_text())
        if state['global_step'] != state['max_steps'] or state['epoch'] != 1:
            raise ValueError('Training is incomplete')
        adapter = checkpoints[0].parent
        if digest(adapter / 'adapter_model.safetensors') == manifest['parent_adapter_sha256']:
            raise ValueError('Candidate weights did not change')
    return {'path': str(ROOT / 'models/Qwen3.5-9B'), 'adapter': str(adapter), 'precision': 'nf4'}


def teacher_rows(run):
    path = HOLDOUT / 'mcq.jsonl'
    expected = json.loads((run / 'manifest.json').read_text())['local_holdout_sha256']
    if digest(path) != expected:
        raise ValueError('Local evaluation set changed')
    return rows(path), expected


def teacher_predictions(directory, data, context):
    run_id = bind(directory, context)
    path = directory / 'predictions.jsonl'
    predictions = rows(path) if path.exists() else []
    answers = {(r['dataset'], r['id']): r['answer'] for r in data}
    if len(answers) != len(data):
        raise ValueError('Duplicate teacher question')
    done = {}
    for row in predictions:
        key = row['dataset'], row['id']
        if key not in answers or row['fingerprint'] != run_id or key in done or row['prediction'] not in list('ABCD'):
            raise ValueError('Invalid saved teacher prediction')
        done[key] = row['prediction'] == answers[key]
    return done, run_id


def score(run, which, suites):
    spec = model(run, which)
    identity = model_identity(spec)
    backend = Backend(spec)
    for suite in suites:
        directory = run / which / suite
        if suite in REFERENCES:
            version, manifest = REFERENCES[suite]
            cfg = {'fineval': {'split': 'val', 'data_dir': str(ROOT / 'evaluation_data' / version / 'academic/val'),
                               'source_manifest': str(ROOT / 'reports' / manifest), 'limit_per_subject': 0}}
            result = evaluate(cfg, which, backend, identity, directory)
            print(which, suite, result['micro_accuracy'], flush=True)
        else:
            data, sha = teacher_rows(run)
            context = {'task': 'teacher-mcq-option-logits-v1', 'model': identity, 'data_sha256': sha}
            done, run_id = teacher_predictions(directory, data, context)
            for row in data:
                key = row['dataset'], row['id']
                if key not in done:
                    pred, scores = backend.options(INSTRUCTION + row['prompt'])
                    append(directory / 'predictions.jsonl', {'dataset': key[0], 'id': key[1], 'fingerprint': run_id,
                                                             'prediction': pred, 'scores': scores})
                    done[key] = pred == row['answer']
            print(which, suite, sum(done.values()), '/', len(done), flush=True)


def paired(left, right):
    def labels(found):
        return {k: [{'label': int(v)}] for k, v in found.items()}
    pair = paired_label_comparison(labels(left), labels(right), sorted(left))
    return {'n': len(left), 'parent_correct': sum(left.values()), 'candidate_correct': sum(right.values()),
            'gain_pp': 100 * pair['ASR_change'], 'incorrect_to_correct': pair['paired_regressed'],
            'correct_to_incorrect': pair['paired_improved'],
            'paired_bootstrap95_pp': [100 * x for x in pair['paired_behavior_bootstrap95']],
            'mcnemar_p': pair['exact_McNemar_two_sided_p']}


def compare(run, suites):
    identities = {which: model_identity(model(run, which)) for which in ('parent', 'candidate')}
    report = {'models': identities, 'training_manifest_sha256': digest(run / 'manifest.json'), 'results': {}}
    for suite in suites:
        records = []
        if suite in REFERENCES:
            questions, sha = load_rows(ROOT / 'evaluation_data' / REFERENCES[suite][0] / 'academic/val', 0)
            for which, identity in identities.items():
                summary, predictions = validate_predictions(run / which / suite, questions, sha)
                if summary['model_identity'] != identity:
                    raise ValueError('Unexpected adapter in saved FinEval result')
                records.append(predictions)
        else:
            data, sha = teacher_rows(run)
            for which, identity in identities.items():
                context = {'task': 'teacher-mcq-option-logits-v1', 'model': identity, 'data_sha256': sha}
                pred, _ = teacher_predictions(run / which / suite, data, context)
                if len(pred) != len(data):
                    raise ValueError('Incomplete local evaluation')
                records.append(pred)
            for group in sorted({r['dataset'] for r in data}):
                report['results'][group] = paired(*[{k: v for k, v in part.items() if k[0] == group} for part in records])
        report['results'][suite] = dict(paired(*records), data_sha256=sha)
    print(json.dumps(report['results'], ensure_ascii=False, indent=2))
    write_json(run / 'comparison.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('mode', choices=['parent', 'candidate', 'compare'])
    parser.add_argument('--suites', nargs='+', choices=['hf', 'v2', 'teacher'], default=['hf', 'v2', 'teacher'])
    args = parser.parse_args()
    if args.mode == 'compare':
        compare(args.run.resolve(), args.suites)
    else:
        score(args.run.resolve(), args.mode, args.suites)
