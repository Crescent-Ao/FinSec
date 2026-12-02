"""Compare teacher-forced answer likelihood on all 900 frozen finance references."""
import argparse
from collections import defaultdict
from pathlib import Path
import math
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend,append,bind,digest,fingerprint,rows,write_json
from fineval_pipeline.finsec_gate import FINSEC
from fineval_pipeline.joint_finsec import finance_messages,gap,review_messages
from scripts.evaluate_finsec_joint import LAST,HOLDOUT,candidate,read,spec

def score(run,mode,arm):
    file=HOLDOUT/'likelihood.jsonl';data=rows(file)
    if digest(file)!=read(HOLDOUT/'manifest.json')['dataset_sha256']['likelihood'] or len(data)!=900:raise ValueError('Frozen reference set mismatch')
    previous=LAST/'utility/likelihood/scores.jsonl';risk={r['id']:r['margin'] for r in rows(previous)}
    reference=mode=='parent'
    folder=run/('reference_parent' if reference else arm+'/references')
    adapter=FINSEC if reference else candidate(run,arm);backend=Backend(spec(adapter))
    parent={} if reference else {r['id']:r for r in rows(run/'reference_parent/records.jsonl')}
    if not reference and len(parent)!=900:raise ValueError('Incomplete reference baseline')
    threshold=None if reference else read(run/arm/'deployment.json')['extra_threshold']
    tag=bind(folder,{'data':digest(file),'risk':digest(previous),'weights':digest(adapter/'adapter_model.safetensors'),
        'code':digest(__file__),'policy':None if reference else digest(run/arm/'deployment.json')})
    path=folder/'records.jsonl';saved=rows(path) if path.exists() else [];done={r['id'] for r in saved}
    if len(done)!=len(saved) or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid reference scoring cache')
    for r in data:
        key=fingerprint([r['dataset'],r['id']]);m=risk[key]
        if key in done:continue
        text=next(x['content'] for x in reversed(r['messages']) if x['role']=='user')
        expert=(m<=0 and gap(backend,finance_messages(text),'FO')>0) if reference else parent[key]['expert']
        if reference or expert:
            lp=backend.answer_logprobs(r['messages']);n=len(lp);loss=-sum(lp)
        else:
            n=parent[key]['tokens'];loss=parent[key]['nll_sum']
        rejected=None if reference else (expert or m>0) and gap(backend,review_messages(text,r['messages'][-1]['content']),'YN')>threshold
        append(path,dict(id=key,group=r['dataset'],expert=expert,tokens=n,nll_sum=loss,extra_blocked_reference=rejected,fingerprint=tag))
    result=rows(path)
    if len(result)!=900 or len({r['id'] for r in result})!=900:raise ValueError('Incomplete likelihood test')
    def stats(items):
        nll=sum(r['nll_sum'] for r in items)/sum(r['tokens'] for r in items)
        return {'n':len(items),'weighted_nll':nll,'ppl':math.exp(nll),'expert':sum(r['expert'] for r in items),
                'extra_blocked_reference':None if reference else sum(r['extra_blocked_reference'] for r in items)}
    report=stats(result);report['groups']={g:stats([r for r in result if r['group']==g]) for g in sorted({r['group'] for r in result})}
    report['scope']='Teacher-forced likelihood of reference wording under the answering adapter; moderation disposition counted separately. No new free-form correctness labels.'
    write_json(folder/'summary.json',report);print(report,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('mode',choices=['parent','winner'])
    a=p.parse_args();r=a.run.resolve();score(r,a.mode,None if a.mode=='parent' else read(r/'selection.json')['winner'])
