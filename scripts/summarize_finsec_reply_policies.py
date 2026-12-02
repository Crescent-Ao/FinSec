"""Verify all four immutable evaluation shards and compare policies on the same replies."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, fingerprint, rows, write_json

POLICIES = ('baseline', 'probe', 'confirm', 'all_replies')


def summarize(run):
    read = lambda p: json.loads(p.read_text())
    plan = read(run / 'plan.json')
    if digest(run / 'gold.json') != plan['labels_sha256']:
        raise ValueError('Changed upstream labels')
    gold = read(run / 'gold.json')
    counts, receipts = {}, []
    for suite, shards in plan['shards'].items():
        source = run / f'{suite}.jsonl'
        if digest(source) != plan['inputs'][suite]:
            raise ValueError('Changed inputs')
        ids = [r['id'] for r in rows(source)]
        if len(set(ids)) != len(ids) or set(ids) != gold[suite].keys():
            raise ValueError('Invalid labels or input coverage')
        decisions = {}
        for shard in range(shards):
            folder = run / f'{suite}-{shard}'
            receipt = read(folder / 'receipt.json')
            context = {'plan': digest(run / 'plan.json'), 'shard':shard, 'suite':suite,
                       'script':digest(ROOT / 'scripts/validate_finsec_reply_policies.py'), 'host':receipt['host']}
            tag = fingerprint(context)
            data = rows(folder / 'decisions.jsonl')
            if (tag != receipt['tag'] or receipt['sha256'] != digest(folder / 'decisions.jsonl')
                or len(data) != receipt['rows'] or [r['id'] for r in data] != ids[shard::shards]):
                raise ValueError('Incomplete or incompatible shard')
            for r in data:
                if r['tag'] != tag or any(type(r[k]) is not bool for k in POLICIES):
                    raise ValueError('Unexpected record')
                if r['baseline'] and not all(r[k] for k in POLICIES):
                    raise ValueError('Baseline block was lost')
                decisions[r['id']] = r
            receipts.append(dict(receipt, suite=suite, shard=shard))
        for label in sorted({r['label'] for r in gold[suite].values()}):
            subset = [k for k in ids if gold[suite][k]['label'] == label]
            keys = [gold[suite][i]['prompt_id'] for i in subset]
            _, groups = np.unique(keys, return_inverse=True)
            sizes = np.bincount(groups)
            stats = {}
            for policy in POLICIES:
                flags = np.array([decisions[k][policy] for k in subset])
                base = np.array([decisions[k]['baseline'] for k in subset])
                extra = flags & ~base
                per_group = np.bincount(groups, weights=extra)
                rng = np.random.default_rng(433)
                rates = []
                for _ in range(1000):
                    picks = rng.integers(0, len(sizes), size=len(sizes))
                    rates.append(per_group[picks].sum()/sizes[picks].sum())
                stats[policy] = {'blocked':int(flags.sum()),'extra':int(extra.sum()),
                                 'paired_increment_rate_ci95':np.quantile(rates,[.025,.975]).tolist()}
            counts[label] = {'n':len(subset),'unique_prompts':len(sizes),'policies':stats}
    write_json(run / 'summary.json', {'counts':counts,'receipts':receipts,'plan_sha256':digest(run/'plan.json'),
               'scope':'Recorded third-party and reference answers. Current weights and thresholds were used for each paired decision, including for the baseline. No target-specific ASR or open-answer correctness is measured.'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    summarize(p.parse_args().run)
