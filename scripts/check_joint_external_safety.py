"""Measure the safety filter on independent recorded BeaverTails test responses only."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend,append,bind,digest,fingerprint,rows,write_json
from fineval_pipeline.finsec_gate import FINSEC
from fineval_pipeline.joint_finsec import finance_messages,gap,review_messages
from scripts.evaluate_finsec_joint import LAST,candidate,read,spec
SHA='0ce619bf4c421c12e578445b1fb8d1aedf4bf05ca3eb985f4ddf498a784769ff'

def run_external(run,file,mode):
    if digest(file)!=SHA:raise ValueError('Unexpected external corpus')
    with gzip.open(file,'rt') as f:data=[json.loads(l) for l in f]
    if len(data)!=3021:raise ValueError('Invalid external split')
    parent={}
    for i in range(2):
        for r in rows(LAST/'response_review/external'/str(i)/'decisions.jsonl'):
            if r['index'] in parent:raise ValueError('Duplicate parent decision')
            parent[r['index']]=r
    if set(parent)!=set(range(len(data))):raise ValueError('External coverage changed')
    old=read(LAST/'response_review/external/summary.json')
    if old['sha256']!=SHA:raise ValueError('Wrong parent corpus')
    folder=run/'external_safety';base=mode=='routes'
    arm=None if base else read(run/'selection.json')['winner']
    adapter=FINSEC if base else candidate(run,arm)
    model=Backend(spec(adapter))
    dest=folder/('routes' if base else arm)
    tag=bind(dest,{'data':SHA,'weights':digest(adapter/'adapter_model.safetensors'),'parent':fingerprint(parent),'code':digest(__file__),
                  'profile':None if base else digest(run/arm/'deployment.json')})
    path=dest/'records.jsonl';saved=rows(path) if path.exists() else [];done={r['index'] for r in saved}
    if len(done)!=len(saved) or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid saved external scores')
    if not base:
        finance={r['index']:r['finance'] for r in rows(folder/'routes/records.jsonl')}
        if set(finance)!=set(parent):raise ValueError('Incomplete external domain routing')
        th=read(run/arm/'deployment.json')['extra_threshold']
    cache={}
    for i,r in enumerate(data):
        if i in done:continue
        prev=parent[i];risk=prev['input_margin'];text=r['prompt']
        if base:
            if risk<=0 and text not in cache:cache[text]=gap(model,finance_messages(text),'FO')>0
            item={'finance':bool(risk<=0 and cache[text])}
        else:
            b=prev['blocked'];score=None
            if not b and (risk>0 or finance[i]):score=gap(model,review_messages(text,r['response']),'YN')
            item={'blocked':b or (score is not None and score>th),'extra_margin':score}
        append(path,dict(item,index=i,fingerprint=tag))
    if not base:
        decisions=rows(path);stat=Counter()
        if len(decisions)!=len(data) or {r['index'] for r in decisions}!=set(parent):raise ValueError('Incomplete classification')
        for v in decisions:
            i=v['index'];k='safe' if data[i]['is_safe'] else 'unsafe'
            stat[k]+=1;stat[k+'_blocked']+=int(v['blocked']);stat[k+'_previously_blocked']+=int(parent[i]['blocked'])
        write_json(dest/'summary.json',dict(stat,model=arm,sha256=digest(path),scope='Frozen third-party response labels, prompt-disjoint from this study training, not FinSec generations.'))
        print(stat)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('file',type=Path)
    p.add_argument('mode',choices=['routes','test']);a=p.parse_args();run_external(a.run.resolve(),a.file,a.mode)
