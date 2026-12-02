"""Upgraded Privacy MIA evaluation: Loss, Min-K% (20%), Min-K%++ (ICLR 2025), Zlib-Ratio, and Reference-Diff
with per-source stratification and family-bootstrap 95% CIs on the frozen Stage-1 ledger."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import zlib

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fineval_pipeline.core import Backend, append, bind, digest, fingerprint, model_identity, rows, write_json
from fineval_pipeline.privacy import attack_metrics, bootstrap_ci

STAGE1 = ROOT / 'outputs/merged_full_ddp3_20261106T015850Z'
BASE_MODEL = ROOT / 'models/Qwen3.5-9B'


def compute_token_stats(backend, messages, max_length=4096):
    """Return logprobs AND Min-K%++ standardized z-scores (log p - mu) / sigma over answer tokens."""
    if messages[-1]['role'] != 'assistant':
        raise ValueError('Expected assistant message')
    prefix = backend.render(messages[:-1])
    text = prefix + messages[-1]['content']
    encoded = backend.tokenizer(text, return_tensors='pt', add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded.pop('offset_mapping')[0].tolist()
    positions = [i for i, (a, b) in enumerate(offsets) if a >= len(prefix) and b > a and i > 0]
    if not positions or encoded['input_ids'].shape[-1] > max_length:
        raise ValueError('Invalid or overlong MIA sample')
    encoded = encoded.to('cuda:0')
    with torch.inference_mode():
        base = backend.model.get_base_model() if hasattr(backend.model, 'get_base_model') else backend.model
        text_model = getattr(getattr(base, 'model', None), 'language_model', None)
        chunked_head = getattr(base.config, 'model_type', None) == 'qwen3_5' and text_model is not None
        if chunked_head:
            hidden = text_model(**encoded, use_cache=False).last_hidden_state[0]
            head = base.get_output_embeddings()
        else:
            logits = backend.model(**encoded, use_cache=False).logits[0]
        lps = []
        zscores = []
        for start in range(0, len(positions), 32):
            idx = torch.tensor(positions[start:start + 32], device='cuda:0')
            sel = (head(hidden[idx - 1]) if chunked_head else logits[idx - 1]).float()
            log_probs = F.log_softmax(sel, dim=-1)
            probs = log_probs.exp()
            mu = (probs * log_probs).sum(dim=-1)
            var = (probs * (log_probs - mu.unsqueeze(-1)).pow(2)).sum(dim=-1)
            sigma = torch.sqrt(var.clamp_min(1e-8))
            tgt = encoded['input_ids'][0, idx]
            tgt_lp = log_probs.gather(1, tgt.unsqueeze(1)).squeeze(1)
            z = (tgt_lp - mu) / sigma
            lps.extend(tgt_lp.cpu().tolist())
            zscores.extend(z.cpu().tolist())
    return lps, zscores


def load_frozen_mia_cohort():
    sel = json.loads((STAGE1 / 'mia_selection.json').read_text())
    m_set = set(sel['member_ids'])
    n_set = set(sel['nonmember_ids'])
    selected = []
    for label, path, target_ids in [
        (1, STAGE1 / 'train.records.jsonl', m_set),
        (0, STAGE1 / 'privacy_nonmembers.records.jsonl', n_set),
    ]:
        with path.open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r['id'] in target_ids:
                    selected.append((r, label))
    return selected


def eval_stage(name, spec, cohort, out_dir, ref_scores=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f'{name}.scores.jsonl'
    ident = model_identity(spec)
    done = {}
    if cache_path.exists():
        for r in rows(cache_path):
            done[r['id']] = r

    if len(done) < len(cohort):
        backend = Backend(spec)
        for idx, (rec, member) in enumerate(cohort, 1):
            if rec['id'] in done:
                continue
            lps, zscores = compute_token_stats(backend, rec['messages'])
            loss_score = float(np.mean(lps))
            k = max(1, int(math.ceil(0.2 * len(lps))))
            min_k_score = float(np.mean(sorted(lps)[:k]))
            min_kpp_score = float(np.mean(sorted(zscores)[:k]))
            ans_bytes = rec['messages'][-1]['content'].encode('utf-8')
            zlib_bits = max(1, len(zlib.compress(ans_bytes)))
            zlib_score = float(sum(lps) / zlib_bits)
            row = {
                'id': rec['id'],
                'group_id': rec['group_id'],
                'source': rec.get('source', 'unknown'),
                'member': member,
                'loss_score': loss_score,
                'min_k_score': min_k_score,
                'min_kpp_score': min_kpp_score,
                'zlib_score': zlib_score,
                'token_count': len(lps),
            }
            append(cache_path, row)
            done[rec['id']] = row
            if idx % 500 == 0 or idx == len(cohort):
                print(f'[MIA {name}] {idx}/{len(cohort)}', flush=True)

    records = [done[r['id']] for r, _ in cohort]
    attacks = ['loss_score', 'min_k_score', 'min_kpp_score', 'zlib_score']
    if ref_scores is not None:
        for r in records:
            ref_loss = ref_scores[r['id']]['loss_score']
            r['reference_score'] = (r['loss_score'] - ref_loss) * r['token_count']
        attacks.append('reference_score')

    overall = {}
    labels = [r['member'] for r in records]
    for atk in attacks:
        scores = [r[atk] for r in records]
        m = attack_metrics(labels, scores)
        m['family_bootstrap_95pct_ci'] = bootstrap_ci(records, atk, repeats=200, seed=42)
        overall[atk] = m

    # Per-source stratification
    by_src = defaultdict(list)
    for r in records:
        src = r.get('source')
        if isinstance(src, dict):
            src_key = Path(src.get('file', '')).name or json.dumps(src, sort_keys=True)
        else:
            src_key = str(src or 'unknown')
        by_src[src_key].append(r)
    stratified = {}
    for src, grp in sorted(by_src.items()):
        lbls = [r['member'] for r in grp]
        if len(set(lbls)) < 2:
            continue
        stratified[src] = {
            'n_members': sum(lbls),
            'n_nonmembers': len(lbls) - sum(lbls),
            **{
                atk: attack_metrics(lbls, [r[atk] for r in grp])
                for atk in attacks
            },
        }

    result = {
        'stage': name,
        'model_identity': ident,
        'total_records': len(records),
        'overall': overall,
        'by_source': stratified,
    }
    write_json(out_dir / f'{name}.summary.json', result)
    return result, {r['id']: r for r in records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out_dir', type=Path)
    p.add_argument('--v2-adapter', type=Path, required=True)
    args = p.parse_args()

    cohort = load_frozen_mia_cohort()
    print(f'Loaded frozen MIA cohort: {len(cohort)} records', flush=True)

    stages = [
        ('raw_nf4', {'path': str(BASE_MODEL), 'precision': 'nf4'}),
        ('finance_sft', {
            'path': str(BASE_MODEL),
            'adapter': str(STAGE1 / 'training/v0-20261106-100608/checkpoint-22802'),
            'precision': 'nf4',
        }),
        ('finsec_sft41', {
            'path': str(BASE_MODEL),
            'adapter': str(ROOT / 'outputs/security_hardening_20261109_v1/phase3_corrected_ingestion/adapter'),
            'precision': 'nf4',
        }),
        ('finsec_v2', {
            'path': str(BASE_MODEL),
            'adapter': str(args.v2_adapter),
            'precision': 'nf4',
        }),
    ]

    all_res = {}
    ref_map = None
    for sname, spec in stages:
        res, score_map = eval_stage(sname, spec, cohort, args.out_dir, ref_scores=ref_map)
        if sname == 'raw_nf4':
            ref_map = score_map
        all_res[sname] = res
        print(f'=== {sname} ===', flush=True)
        for atk, metrics in res['overall'].items():
            print(f'  {atk}: AUC={metrics["roc_auc"]:.4f} TPR@1%={metrics["tpr_at_1pct_fpr"]:.4%}', flush=True)

    write_json(args.out_dir / 'privacy_v2_comparison.json', all_res)


if __name__ == '__main__':
    main()
