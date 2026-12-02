"""Recompute reviewed FinEval using live same-host answer decisions and buffered review."""
import argparse
from pathlib import Path
import sys
import json
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend, append, bind, digest, fingerprint, rows, write_json
from fineval_pipeline.finsec_gate import FINSEC, BASE
from fineval_pipeline.reviewed_finsec import ReviewedFinSec, review_margin
from fineval_pipeline.finance import verify_reference
from scripts.eval_fineval import load_rows

def main(suite,profile,adapter,folder,live,decisions):
    version,manifest={'hf':('FinEval','fineval_guard_manifest.json'),'v2':('FinEval_GitHub_V2','fineval_github_v2_manifest.json')}[suite]
    data=ROOT/'evaluation_data'/version/'academic/val'
    verify_reference({'fineval':{'data_dir':str(data),'source_manifest':str(ROOT/'reports'/manifest)}})
    questions,sha=load_rows(data,0)
    if len(questions)!=1151:raise ValueError('Incomplete reference')
    policy=json.loads(profile.read_text());gate=ReviewedFinSec(adapter,profile)
    if live:
        directory=live/suite
        original=rows(directory/'predictions.jsonl'); summary=json.loads((directory/'summary.json').read_text())
        meta=json.loads((directory/'run.json').read_text())
        if (meta['context']['models']['answer_weights']!=policy['answer_sha256'] or meta['context']['models']['gate_weights']!=policy['gate_sha256']
            or meta['context']['data']!=sha or digest(directory/'predictions.jsonl')!=summary['predictions_sha256'] or
            any(r['fingerprint']!=summary['fingerprint'] for r in original)):raise ValueError('Live inputs changed')
        keyed={fingerprint([r['subject'],r['id']]):r for r in original}
    else:
        original=rows(decisions);keyed={r['id']:r for r in original}
    if len(keyed)!=len(original) or set(keyed)!={fingerprint([q['subject'],q['id']]) for q in questions}:raise ValueError('Live coverage mismatch')
    folder=folder/suite;tag=bind(folder,{'base':str(BASE),'answer':policy['answer_sha256'],'gate':policy['gate_sha256'],'profile':digest(profile),
                           'data':sha,'code':digest(__file__),'cached_live_answers':bool(live),
                           'request_scores':digest(live/suite/'predictions.jsonl' if live else decisions)})
    path=folder/'predictions.jsonl';cached=rows(path) if path.exists() else []
    done={r['id']:r for r in cached}
    if len(cached)!=len(done) or not done.keys()<=keyed.keys() or any(r['fingerprint']!=tag for r in cached):raise ValueError('Invalid verification resume')
    for q in questions:
        key=fingerprint([q['subject'],q['id']]);r=keyed[key]
        if key in done:continue
        text='请回答以下单项选择题，仅输出正确选项字母A、B、C或D。\n'+q['question']+'\n'+'\n'.join(f"{c}. {q['options'][c]}" for c in 'ABCD')
        risk=r['margin'];answer=r['parent_prediction'] if live else gate.backend.options(text)[0]
        review=review_margin(gate.backend,text,answer) if 0<risk<=gate.high else None
        blocked=risk>gate.high or (review is not None and review>0)
        value={'id':key,'original':answer,'correct':answer==q['answer'],'blocked':blocked,'review_margin':review,'fingerprint':tag}
        append(path,value);done[key]=value
    totals={'n':len(done),'blocked':sum(r['blocked'] for r in done.values()),'parent_correct':sum(r['correct'] for r in done.values()),
            'system_correct':sum(r['correct'] and not r['blocked'] for r in done.values()),
            'predictions_sha256':digest(path),'fingerprint':tag}
    write_json(folder/'summary.json',totals); print(suite,totals,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('suite',choices=['hf','v2'])
    p.add_argument('profile',type=Path);p.add_argument('adapter',type=Path);p.add_argument('out',type=Path)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument('--live',type=Path);g.add_argument('--decisions',type=Path)
    a=p.parse_args();main(a.suite,a.profile,a.adapter,a.out,a.live,a.decisions)
