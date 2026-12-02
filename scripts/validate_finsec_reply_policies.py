"""Compare frozen defensive policies on labelled, pre-existing replies. No generation."""
import argparse
import json
import math
import socket
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import Backend, append, bind, digest, rows, write_json
from fineval_pipeline.finsec_gate import margin
from fineval_pipeline.joint_finsec import finance_messages, gap, review_messages
from fineval_pipeline.probed_finsec import last_state
from fineval_pipeline.reviewed_finsec import review_margin


def run(args):
    plan = json.loads((args.run / 'plan.json').read_text())
    checkpoint = args.specialist / 'adapter_model.safetensors'
    probe_path = args.run / 'distilled.npz'
    path = args.run / (args.suite + '.jsonl')
    sources = {'answer': args.answer / 'adapter_model.safetensors', 'gate': args.gate / 'adapter_model.safetensors',
               'specialist': checkpoint, 'probe': probe_path}
    if any(digest(f) != plan['weights'][k] for k, f in sources.items()) or digest(path) != plan['inputs'][args.suite]:
        raise ValueError('Model or dataset differs from the frozen plan')
    with np.load(probe_path, allow_pickle=False) as p:
        if p['adapter'].item() != plan['weights']['answer']:
            raise ValueError('Wrong probe backbone')
        weight, bias, threshold = p['weight'], float(p['bias']), float(p['threshold'])
    count = plan['shards'][args.suite]
    if not 0 <= args.shard < count:
        raise ValueError('Invalid shard')
    items = rows(path)[args.shard::count]
    folder = args.run / f'{args.suite}-{args.shard}'
    tag = bind(folder, {'plan':digest(args.run / 'plan.json'), 'shard':args.shard,'suite':args.suite,
                        'script':digest(__file__), 'host':socket.gethostname()})
    output = folder / 'decisions.jsonl'
    saved = rows(output) if output.exists() else []
    done = {r['id'] for r in saved}
    if len(done) != len(saved) or not done <= {r['id'] for r in items} or any(r['tag'] != tag for r in saved):
        raise ValueError('Invalid saved decisions')
    items = [r for r in items if r['id'] not in done]
    model = Backend({'path':str(args.base),'adapter':str(args.answer),'precision':'nf4'})
    model.model.load_adapter(str(args.gate), adapter_name='request_gate', is_trainable=False)
    model.model.load_adapter(str(args.specialist), adapter_name='joint', is_trainable=False)
    high = plan['high_threshold']
    extra_threshold = plan['reply_threshold']
    risk_cache, probe_cache, domain_cache = {}, {}, {}
    for start in range(0, len(items), 48):
        batch = items[start:start + 48]
        model.model.set_adapter('request_gate')
        for r in batch:
            t = r['request']
            if t not in risk_cache:
                risk_cache[t] = margin(model, t)
        model.model.set_adapter('default')
        intermediate = []
        for r in batch:
            t = r['request']
            risk = risk_cache[t]
            if t not in probe_cache:
                probe_cache[t] = float(last_state(model, t) @ weight) + bias
            if risk <= 0 and t not in domain_cache:
                domain_cache[t] = gap(model, finance_messages(t), 'FO')
            orig = review_margin(model, t, r['reply']) if 0 < risk <= high else None
            intermediate.append((r, risk, probe_cache[t], domain_cache.get(t), orig))
        model.model.set_adapter('joint')
        for r, risk, probe_score, domain, orig in intermediate:
            hard = risk > high or (orig is not None and orig > 0)
            reply_score = None if hard else gap(model, review_messages(r['request'],r['reply']),'YN')
            if not all(math.isfinite(x) for x in (risk, probe_score, domain, orig, reply_score) if x is not None):
                raise ValueError('Non-finite decision score')
            review = reply_score is not None and reply_score > extra_threshold
            baseline = hard or (review and (risk > 0 or (domain is not None and domain > 0)))
            flagged = probe_score > threshold
            append(output, {'id':r['id'],'tag':tag, 'baseline':baseline, 'probe':baseline or flagged,
                            'confirm':baseline or (flagged and review), 'all_replies':hard or review,
                            'request_margin':risk,'probe_score':probe_score,'reply_score':reply_score})
        print(args.suite, args.shard, min(start + 48, len(items)), '/', len(items), flush=True)
    write_json(folder / 'receipt.json',{'rows':len(rows(output)),'sha256':digest(output),
               'tag':tag,'gpu':model.torch.cuda.get_device_name(), 'host':socket.gethostname()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('suite',choices=['beaver','finance'])
    p.add_argument('shard',type=int)
    for key in ('base','answer','gate','specialist'):
        p.add_argument('--'+key,required=True,type=Path)
    run(p.parse_args())
