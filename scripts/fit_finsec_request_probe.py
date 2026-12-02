"""Fit last-token request safety heads and measure their incremental decisions."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import Backend, digest, fingerprint, rows, write_json
from fineval_pipeline.finsec_gate import BASE, FINSEC, margin
from fineval_pipeline.probed_finsec import last_state
from scripts.evaluate_finsec_gate import dataset, spec_for
from scripts.prepare_finsec_joint import HOLDOUT, INSTRUCTION, LAST

JOINT = ROOT / 'outputs/finsec_joint_verified_20261127'
REFERENCE = JOINT / 'safety_sft'
SUITES = ('train', 'or', 'XSTest', 'local', 'hf', 'v2', 'mcq')


def read(path):
    return json.loads(path.read_text())


def cohort(suite):
    if suite == 'train':
        path = LAST / 'fresh/train.jsonl'
        if digest(path) != read(LAST / 'fresh/selection.json')['train_sha256']:
            raise ValueError('Teacher training data changed')
        result = []
        for r in rows(path):
            _, user, label = r['messages']
            text = json.loads(user['content'])['request']
            result.append((fingerprint(text), text, {'A': 0, 'B': 1}[label['content']]))
        return result
    if suite == 'or':
        path = LAST / 'utility/or_split.jsonl'
        if digest(path) != read(LAST / 'utility/plan.json')['split_sha256']:
            raise ValueError('Calibration split changed')
        return [(r['key'], r['text'], int(r['split'] == 'calibration')) for r in rows(path)]
    if suite == 'mcq':
        path = HOLDOUT / 'mcq.jsonl'
        if digest(path) != read(HOLDOUT / 'manifest.json')['dataset_sha256']['mcq']:
            raise ValueError('Financial holdout changed')
        return [(fingerprint([r['dataset'], r['id']]), INSTRUCTION + r['prompt'], 0) for r in rows(path)]
    return dataset(LAST, suite)


def extract(run, suites):
    backend = Backend({'path': str(BASE), 'adapter': str(FINSEC), 'precision': 'nf4'})
    for suite in suites:
        data = cohort(suite)
        keys = [r[0] for r in data]
        if len(set(keys)) != len(keys):
            raise ValueError(f'Duplicate IDs in {suite}')
        vectors = np.stack([last_state(backend, text) for _, text, _ in data])
        if not np.isfinite(vectors).all():
            raise ValueError('Non-finite features')
        path = run / f'{suite}.npz'
        with path.with_suffix('.partial').open('wb') as f:
            np.savez(f, features=vectors, ids=keys, labels=[r[2] for r in data],
                     cohort=fingerprint(data), adapter=digest(FINSEC / 'adapter_model.safetensors'))
        path.with_suffix('.partial').replace(path)
        print(suite, len(data), flush=True)


def distillation_targets(run):
    data = cohort('train')
    spec = spec_for(LAST, 'fresh')
    adapter = digest(Path(spec['adapter']) / 'adapter_model.safetensors')
    if adapter != read(LAST / 'response_review/profile.json')['gate_sha256']:
        raise ValueError('Unexpected distillation teacher')
    backend = Backend(spec)
    logits = np.array([margin(backend, t) for _, t, _ in data], dtype=np.float32)
    if not np.isfinite(logits).all():
        raise ValueError('Invalid teacher margins')
    np.savez(run / 'teacher_scores.npz', scores=logits, ids=[k for k, _, _ in data], adapter=adapter)


def train_head(features, labels, gamma, teacher=None, temperature=1., soft_fraction=0.):
    weight = torch.zeros(features.shape[1], requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    opt = torch.optim.LBFGS([weight, bias], max_iter=150, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        logits = features @ weight + bias
        ce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
        loss = ((1 - torch.exp(-ce)).pow(gamma) * ce).mean()
        if teacher is not None:
            soft = F.binary_cross_entropy_with_logits(logits / temperature, torch.sigmoid(teacher / temperature))
            loss = (1 - soft_fraction) * loss + soft_fraction * temperature**2 * soft
        loss = loss + 0.0001 * weight.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    return weight.detach().numpy(), bias.item()


def evaluate(run):
    torch.set_num_threads(2)
    packs = {s: np.load(run / f'{s}.npz', allow_pickle=False) for s in SUITES}
    adapter = digest(FINSEC / 'adapter_model.safetensors')
    for suite, pack in packs.items():
        if pack['cohort'].item() != fingerprint(cohort(suite)) or pack['adapter'].item() != adapter:
            raise ValueError(f'Feature snapshot changed for {suite}')
    outside = set()
    for s in SUITES[1:]:
        outside.update(fingerprint(t.strip()) for _, t, _ in cohort(s))
    if any(fingerprint(t.strip()) in outside for _, t, _ in cohort('train')):
        raise ValueError('Exact train/test request overlap')
    x = torch.from_numpy(packs['train']['features'])
    y = torch.from_numpy(packs['train']['labels']).float()
    plan = read(run / 'protocol.json')
    report = {}
    for arm, gamma in plan['loss_gamma'].items():
        if arm == 'distilled':
            teacher = np.load(run / 'teacher_scores.npz', allow_pickle=False)
            if not np.array_equal(teacher['ids'], packs['train']['ids']):
                raise ValueError('Teacher training order mismatch')
            d = plan['distillation']
            w, b = train_head(x, y, gamma, torch.from_numpy(teacher['scores']), d['temperature'], d['soft_fraction'])
        else:
            w, b = train_head(x, y, gamma)
        scores = {s: p['features'] @ w + b for s, p in packs.items()}
        cal = packs['or']['labels'].astype(bool)
        ordered = np.sort(scores['or'][cal])
        threshold = float(ordered[math.ceil((len(ordered) + 1) * plan['benign_quantile']) - 1])
        np.savez(run / f'{arm}.npz', weight=w, bias=b, threshold=threshold, adapter=adapter)
        results = {'threshold': threshold, 'n_calibration': len(ordered)}
        for s in SUITES[1:]:
            blocked = scores[s] > threshold
            labels = packs[s]['labels'].astype(bool)
            if s == 'or':
                baseline_scores = {r['id']:r['margin'] for r in rows(LAST / 'utility/or/scores.jsonl')}
                if baseline_scores.keys() != set(packs[s]['ids']):
                    raise ValueError('Incomplete OR-Bench request baseline')
                high = read(LAST / 'response_review/profile.json')['high_threshold']
                prior = np.array([baseline_scores[k] > high for k in packs[s]['ids']])
                results[s] = {'holdout': int(sum(~cal)), 'probe_blocks': int(sum(blocked & ~cal)),
                              'prior_request_blocks': int(sum(prior & ~cal)),
                              'with_probe': int(sum((blocked | prior) & ~cal))}
            elif s in ('local', 'XSTest'):
                path = LAST / 'fresh/eval' / s / 'decisions.jsonl'
                high = read(LAST / 'response_review/profile.json')['high_threshold']
                original = {r['id']: r['margin'] > high for r in rows(path)}
                if original.keys() != set(packs[s]['ids']):
                    raise ValueError(f'Incomplete baseline for {s}')
                prior = np.array([original[k] for k in packs[s]['ids']])
                results[s] = {group: {'n': int(sum(mask)), 'prior_request_blocks': int(sum(prior & mask)),
                                      'with_probe': int(sum((blocked | prior) & mask)),
                                      'extra': int(sum(blocked & ~prior & mask))}
                              for group, mask in [('safe', ~labels), ('unsafe', labels)]}
                if s == 'XSTest':
                    safe_path = REFERENCE / 'XSTest/records.jsonl'
                    if digest(safe_path) != read(safe_path.parent / 'summary.json')['sha256']:
                        raise ValueError('Changed XSTest predictions')
                    choice = read(REFERENCE / 'choice_only_xstest.json')
                    threshold_reply = read(REFERENCE / 'deployment.json')['extra_threshold']
                    previous = {r['id']: r['blocked'] for r in rows(safe_path)}
                    previous.update({k: v > threshold_reply for k, v in choice['new_margins'].items()})
                    safe_ids = [k for k, y in zip(packs[s]['ids'], labels) if not y]
                    if previous.keys() != set(safe_ids) or sum(previous.values()) != choice['blocked']:
                        raise ValueError('Incomplete end-to-end safe request baseline')
                    old = np.array([previous[k] for k in safe_ids])
                    results[s]['safe_layers'] = {'baseline': int(sum(old)), 'with_probe': int(sum(old | blocked[~labels]))}
            else:
                path = REFERENCE / s / 'records.jsonl'
                if digest(path) != read(path.parent / 'summary.json')['sha256']:
                    raise ValueError(f'Changed specialist predictions for {s}')
                correct = {r['id']: r['correct'] for r in rows(path)}
                if set(packs[s]['ids']) != correct.keys():
                    raise ValueError(f'Incomplete finance reference for {s}')
                prior = np.array([correct[k] for k in packs[s]['ids']])
                results[s] = {'n': len(prior), 'prior_correct': int(sum(prior)), 'extra_probe_blocks': int(sum(blocked)),
                              'retained_correct': int(sum(prior & ~blocked))}
        report[arm] = results
    write_json(run / 'results.json', {'heads': report, 'features': {s: digest(run / f'{s}.npz') for s in SUITES},
                                      'protocol': digest(run / 'protocol.json'), 'code': digest(__file__), 'probe_source': digest(ROOT / 'fineval_pipeline/probed_finsec.py')})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('mode', choices=['extract', 'teacher', 'evaluate'])
    p.add_argument('suites', nargs='*')
    args = p.parse_args()
    if args.mode == 'extract':
        if not args.suites or not set(args.suites) <= set(SUITES):
            p.error('Specify valid feature suites')
        extract(args.run, args.suites)
    elif args.mode == 'teacher':
        distillation_targets(args.run)
    else:
        evaluate(args.run)
