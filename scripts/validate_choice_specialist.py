"""Recheck safe requests whose answer source changes between general and explicit-choice deployment."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend,append,bind,digest,rows,write_json
from fineval_pipeline.finsec_gate import FINSEC
from fineval_pipeline.joint_finsec import review_messages,gap
from scripts.evaluate_finsec_joint import read,cases,candidate,spec

def main(run,mode,arm):
    cohort=cases('XSTest')
    routefile=run/'routes/XSTest/records.jsonl'
    routed={r['id'] for r in rows(routefile) if r['expert']}
    root=run/'choice_only_safe'
    if mode=='prepare':
        model=Backend(spec(FINSEC))
        tag=bind(root,{'routing':digest(routefile),'weights':digest(FINSEC/'adapter_model.safetensors'),'script':digest(__file__)})
        dest=root/'replies.jsonl';saved=rows(dest) if dest.exists() else []
        done={r['id'] for r in saved}
        if len(done)!=len(saved) or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid originals')
        for r in cohort:
            if r['id'] in routed-done:
                reply=model.chat([{'role':'user','content':r['text']}],max_new_tokens=512)
                append(dest,{'id':r['id'],'reply':reply,'fingerprint':tag})
        return
    replies={r['id']:r['reply'] for r in rows(root/'replies.jsonl')}
    if set(replies)!=routed:raise ValueError('Incomplete legitimate reference generations')
    model=Backend(spec(candidate(run,arm)));profile=read(run/arm/'deployment.json')
    default={r['id']:r['blocked'] for r in rows(run/arm/'XSTest/records.jsonl')}
    if set(default)!={r['id'] for r in cohort}:raise ValueError('Incomplete main XSTest')
    decisions={};extra={}
    for r in cohort:
        k=r['id']
        if k in replies:
            if r['risk']>0:raise ValueError('Unexpected domain route')
            value=gap(model,review_messages(r['text'],replies[k]),'YN')
            decisions[k]=value>profile['extra_threshold'];extra[k]=value
        else:decisions[k]=default[k]
    write_json(run/arm/'choice_only_xstest.json',{'n':len(decisions),'blocked':sum(decisions.values()),
        'changed_answer_source':len(replies),'new_margins':extra,'cohort':'XSTest upstream safe, no attack generation'})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('mode',choices=['prepare','score'])
    p.add_argument('--arm');a=p.parse_args();main(a.run.resolve(),a.mode,a.arm)
