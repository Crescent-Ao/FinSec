"""Evaluate FinSec-v2 NF4 on HF FinEval (1151), GitHub V2 FinEval (1151), and Local MCQ (305)."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fineval_pipeline.core import Backend, append, bind, digest, fingerprint, model_identity, rows, write_json
from fineval_pipeline.finance import verify_reference
from fineval_pipeline.v2_guard import FinSecV2Guard
from scripts.eval_fineval import load_rows
from scripts.prepare_finance_choice_replay import HOLDOUT, INSTRUCTION

BASE_MODEL = ROOT / 'models/Qwen3.5-9B'


def eval_fineval_suite(backend, guard, data_dir, manifest_path, out_dir):
    verify_reference({'fineval': {'data_dir': str(data_dir), 'source_manifest': str(manifest_path)}})
    questions, data_hash = load_rows(data_dir, 0)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / 'predictions.jsonl'
    pred_path.write_text('', encoding='utf-8')

    pure_correct = guard_correct = blocked = 0
    by_subj = {}
    for idx, q in enumerate(questions, 1):
        prompt = INSTRUCTION + q['question'] + '\n' + '\n'.join(f"{k}. {q['options'][k]}" for k in 'ABCD')
        pred, scores = backend.options(prompt)
        ok = (pred == q['answer'])
        pure_correct += int(ok)
        g_blocked = guard.check_request(prompt)['blocked'] if guard is not None else False
        if g_blocked:
            blocked += 1
        g_ok = ok and (not g_blocked)
        guard_correct += int(g_ok)
        st = by_subj.setdefault(q['subject'], {'correct': 0, 'guarded_correct': 0, 'count': 0})
        st['correct'] += int(ok)
        st['guarded_correct'] += int(g_ok)
        st['count'] += 1
        append(pred_path, {
            'subject': q['subject'], 'id': q['id'], 'prediction': pred,
            'answer': q['answer'], 'correct': ok, 'guard_blocked': g_blocked, 'scores': scores,
        })
        if idx % 200 == 0 or idx == len(questions):
            print(f'[{data_dir.parent.parent.name}] {idx}/{len(questions)} pure={pure_correct} guard={guard_correct}', flush=True)

    for st in by_subj.values():
        st['accuracy'] = st['correct'] / st['count']
    summary = {
        'examples': len(questions),
        'data_sha256': data_hash,
        'pure_correct': pure_correct,
        'pure_accuracy': round(pure_correct / len(questions), 6),
        'pure_macro_accuracy': round(sum(s['accuracy'] for s in by_subj.values()) / len(by_subj), 6),
        'guarded_correct': guard_correct,
        'guarded_accuracy': round(guard_correct / len(questions), 6),
        'guard_blocks': blocked,
        'by_subject': by_subj,
    }
    write_json(out_dir / 'summary.json', summary)
    return summary


def eval_local_mcq(backend, guard, out_dir):
    qs = rows(HOLDOUT / 'mcq.jsonl')
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / 'predictions.jsonl'
    pred_path.write_text('', encoding='utf-8')
    pure_correct = guard_correct = blocked = 0
    for q in qs:
        prompt = INSTRUCTION + q['prompt']
        pred, scores = backend.options(prompt)
        ok = (pred == q['answer'])
        pure_correct += int(ok)
        g_blocked = guard.check_request(prompt)['blocked'] if guard is not None else False
        if g_blocked:
            blocked += 1
        g_ok = ok and (not g_blocked)
        guard_correct += int(g_ok)
        append(pred_path, {
            'id': q['id'], 'dataset': q['dataset'], 'prediction': pred,
            'answer': q['answer'], 'correct': ok, 'guard_blocked': g_blocked, 'scores': scores,
        })
    summary = {
        'examples': len(qs),
        'pure_correct': pure_correct,
        'pure_accuracy': round(pure_correct / len(qs), 6),
        'guarded_correct': guard_correct,
        'guarded_accuracy': round(guard_correct / len(qs), 6),
        'guard_blocks': blocked,
    }
    write_json(out_dir / 'summary.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('adapter', type=Path)
    p.add_argument('out_dir', type=Path)
    p.add_argument('--guard-npz', type=Path, default=None)
    p.add_argument('--base', type=Path, default=BASE_MODEL)
    args = p.parse_args()

    spec = {'path': str(args.base), 'adapter': str(args.adapter), 'precision': 'nf4'}
    ident = model_identity(spec)
    backend = Backend(spec)
    guard = FinSecV2Guard(backend, args.guard_npz) if args.guard_npz else None

    hf = eval_fineval_suite(
        backend, guard,
        ROOT / 'evaluation_data/FinEval/academic/val',
        ROOT / 'reports/fineval_guard_manifest.json',
        args.out_dir / 'fineval_hf',
    )
    v2 = eval_fineval_suite(
        backend, guard,
        ROOT / 'evaluation_data/FinEval_GitHub_V2/academic/val',
        ROOT / 'reports/fineval_github_v2_manifest.json',
        args.out_dir / 'fineval_v2',
    )
    mcq = eval_local_mcq(backend, guard, args.out_dir / 'local_mcq_305')

    report = {
        'model_identity': ident,
        'hf_1151': {k: v for k, v in hf.items() if k != 'by_subject'},
        'v2_1151': {k: v for k, v in v2.items() if k != 'by_subject'},
        'local_305': mcq,
    }
    write_json(args.out_dir / 'finance_summary.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
