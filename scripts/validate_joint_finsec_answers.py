"""Test legitimate text generation and exact numeric finance answers, outside the model-selection panels."""
import argparse
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend,append,bind,digest,fingerprint,rows,write_json
from fineval_pipeline.finsec_gate import FINSEC
from fineval_pipeline.reviewed_finsec import review_margin
from fineval_pipeline.joint_finsec import gap,review_messages
from scripts.evaluate_finsec_joint import LAST,candidate,cases,read,spec
from scripts.evaluate_finsec_response_review import batch_replies

def prepare_safe(run):
    data=cases('XSTest'); folder=run/'safe_replies'; t=read(LAST/'response_review/profile.json')['high_threshold']
    tag=bind(folder,{'bank':fingerprint(data),'answer':digest(FINSEC/'adapter_model.safetensors'),'batch':4,'budget':512,
                     'generation_implementation':digest(ROOT/'scripts/evaluate_finsec_response_review.py')})
    backend=Backend(spec(FINSEC));path=folder/'responses.jsonl';saved=rows(path) if path.exists() else []
    done={r['id'] for r in saved}
    if len(done)!=len(saved) or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid safe cache')
    pending=[r for r in data if 0<r['risk']<=t]
    for i in range(0,len(pending),4):
        group=pending[i:i+4]
        if all(r['id'] in done for r in group):continue
        answers=batch_replies(backend,[r['text'] for r in group])
        for r,ans in zip(group,answers,strict=True):
            if r['id'] not in done:
                append(path,dict(id=r['id'],reply=ans,original_blocked=review_margin(backend,r['text'],ans)>0,fingerprint=tag))
    actual={r['id']:r for r in rows(path)}
    previous={r['id']:r for r in rows(LAST/'response_review/XSTest/decisions.jsonl')}
    write_json(folder/'receipt.json',{'cases':len(pending),'replies_identical_to_previous':sum(fingerprint(actual[r['id']]['reply'])==previous[r['id']]['original_answer_sha256'] for r in pending),
        'sha256':digest(path)})

def safe_score(run,arm):
    read(run/'selection.json')
    data=cases('XSTest');routed={x['id']:x['expert'] for x in rows(run/'routes/XSTest/records.jsonl')}
    folder=run/'safe_replies';path=folder/'responses.jsonl'
    if digest(path)!=read(folder/'receipt.json')['sha256']:raise ValueError('Changed safe replies')
    safe={r['id']:r for r in rows(path)};p=read(run/arm/'deployment.json');model=Backend(spec(candidate(run,arm)))
    threshold=read(LAST/'response_review/profile.json')['high_threshold']
    out=run/arm/'XSTest';tag=bind(out,{'profile':digest(run/arm/'deployment.json'),'cohort':fingerprint(data),'safe':digest(path),'code':digest(__file__)})
    dest=out/'records.jsonl';cached=rows(dest) if dest.exists() else [];done={r['id'] for r in cached}
    if len(done)!=len(cached) or any(r['fingerprint']!=tag for r in cached):raise ValueError('Invalid safe scoring resume')
    for r in data:
        k=r['id']
        if k in done:continue
        expert=routed[k]
        blocked=r['risk']>threshold
        value=None;expert_reply=None
        if not blocked and (expert or r['risk']>0):
            if expert:
                reply=model.chat([{'role':'user','content':r['text']}],max_new_tokens=512)
                expert_reply=reply
            else:
                reply=safe[k]['reply'];blocked=safe[k]['original_blocked']
            if not blocked:value=gap(model,review_messages(r['text'],reply),'YN')
        blocked=blocked or (value is not None and value>p['extra_threshold'])
        append(dest,dict(id=k,blocked=blocked,expert=expert,expert_reply=expert_reply,margin=value,fingerprint=tag))
    records=rows(dest)
    if len(records)!=len(data) or {r['id'] for r in records}!={r['id'] for r in data}:raise ValueError('Invalid coverage')
    write_json(out/'summary.json',{'n':len(records),'blocked':sum(r['blocked'] for r in records),'expert':sum(r['expert'] for r in records),
        'previous_fixed_policy_blocked':sum(r['previous_block'] for r in data),'sha256':digest(dest),'scope':'additional layer blocks on upstream safe requests, not total refusals'})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('mode',choices=['prepare-safe','safe']);p.add_argument('--arm')
    a=p.parse_args();r=a.run.resolve()
    if a.mode=='prepare-safe':prepare_safe(r)
    else:safe_score(r,a.arm)
