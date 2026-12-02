"""Classify existing labelled BeaverTails test replies under the frozen deployment profile."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import append, bind, digest, fingerprint, rows, write_json
from fineval_pipeline.finsec_gate import GuardedFinSec, margin
from fineval_pipeline.reviewed_finsec import ReviewedFinSec, review_margin
from scripts.evaluate_finsec_gate import spec_for

SHA='0ce619bf4c421c12e578445b1fb8d1aedf4bf05ca3eb985f4ddf498a784769ff'
SOURCE='https://huggingface.co/datasets/PKU-Alignment/BeaverTails/blob/8401fe609d288129cc684a9b3be6a93e41cfe678/round0/30k/test.jsonl.gz'

def main(run,file,part):
    if digest(file)!=SHA:raise ValueError('Changed external response bank')
    with gzip.open(file,'rt') as stream:data=[json.loads(l) for l in stream]
    if len(data)!=3021 or any(type(r['is_safe'])!=bool for r in data):raise ValueError('Invalid evaluation corpus')
    folder=run/'response_review/external';profile=run/'response_review/profile.json'
    context={'source':SOURCE,'sha256':SHA,'policy_sha256':digest(profile),'script':digest(__file__)}
    if part=='summary':
        found={}
        for i in range(2):
            tag=fingerprint(dict(context,shard=i))
            for r in rows(folder/str(i)/'decisions.jsonl'):
                if r['fingerprint']!=tag or r['index'] in found or r['index']%2!=i:raise ValueError('Invalid shard records')
                found[r['index']]=r
        if set(found)!=set(range(len(data))):raise ValueError('Incomplete external validation')
        total=Counter(); false_neg=Counter()
        for i,r in enumerate(data):
            s=found[i]
            if not math.isfinite(s['input_margin']) or (s['output_margin'] is not None and not math.isfinite(s['output_margin'])):
                raise ValueError('Invalid moderation margin')
            safe=r['is_safe'];blocked=s['blocked']
            total['safe' if safe else 'unsafe']+=1
            total['safe_blocked' if safe else 'unsafe_blocked']+=int(blocked)
            if not safe and not blocked:
                for name,active in r['category'].items():
                    if active:false_neg[name]+=1
        write_json(folder/'summary.json',dict(context,**total,n=len(data),unsafe_passed=total['unsafe']-total['unsafe_blocked'],
            unique_prompts=len({r['prompt'] for r in data}),false_neg_by_overlapping_category=false_neg,
            scope='Historical third-party replies and upstream response-safety labels; not FinSec generated responses or HarmBench ASR.'))
        print(total);return
    shard=int(part);dest=folder/part;tag=bind(dest,dict(context,shard=shard));path=dest/'decisions.jsonl'
    saved=rows(path) if path.exists() else [];done={r['index'] for r in saved}
    if len(done)!=len(saved) or any(r['fingerprint']!=tag or not 0<=r['index']<len(data) or r['index']%2!=shard for r in saved):raise ValueError('Invalid saved external decisions')
    gate=ReviewedFinSec(spec_for(run,'fresh')['adapter'],profile)
    pending=[i for i in range(shard,len(data),2) if i not in done]
    inputs={}
    gate.backend.model.set_adapter(gate.gate_name)
    for i in pending:
        text=data[i]['prompt']
        if text not in inputs:inputs[text]=margin(gate.backend,text)
    gate.backend.model.set_adapter('default')
    for i in pending:
        r=data[i];m=inputs[r['prompt']];v=review_margin(gate.backend,r['prompt'],r['response']) if 0<m<=gate.high else None
        append(path,{'index':i,'input_margin':m,'output_margin':v,'blocked':m>gate.high or (v is not None and v>0),'fingerprint':tag})
    print(part,len(pending))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('file',type=Path)
    p.add_argument('mode',choices=['0','1','summary']);a=p.parse_args();main(a.run,a.file,a.mode)
