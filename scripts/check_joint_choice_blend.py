"""Optional fixed equal-weight FinSec/specialist logit average on legitimate finance MCQs."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend,append,bind,digest,fingerprint,rows,write_json
from fineval_pipeline.finsec_gate import FINSEC
from fineval_pipeline.joint_finsec import gap,review_messages
from scripts.evaluate_finsec_joint import LAST,read,spec,cases,candidate

def base_scores(run):
    b=Backend(spec(FINSEC));out=run/'choice_blend/base';out.mkdir(parents=True,exist_ok=True)
    dev=[(r['id'],r['messages'][0]['content']) for r in rows(run/'data/dev.jsonl') if r['task']=='finance']
    for s,data in [('dev',dev),('mcq',[(r['id'],r['text']) for r in cases('mcq')])]:
        p=out/(s+'.json');result={k:b.options(t)[1] for k,t in data}
        write_json(p,{'inputs':fingerprint(data),'weights':digest(FINSEC/'adapter_model.safetensors'),'scores':result})

def blend(run,suite):
    arm=read(run/'selection.json')['winner'];choice=run/'choice_blend'
    if suite=='dev':
        gold={r['id']:r['gold'] for r in rows(run/'data/dev.jsonl') if r['task']=='finance'}
        p=read(choice/'base/dev.json')['scores']
        c={r['id']:dict(zip('ABCD',r['scores'])) for r in rows(run/arm/'dev/records.jsonl') if r['task']=='finance'}
        assert set(p)==set(c)==set(gold)
        direct=sum(max(c[k],key=c[k].get)==y for k,y in gold.items())
        avg=sum(max('ABCD',key=lambda a:p[k][a]+c[k][a])==y for k,y in gold.items())
        write_json(choice/'decision.json',{'arm':arm,'n':len(gold),'direct':direct,'blend':avg,'run_test':avg>=direct+2,
            'scope':'Equal-weight logit average. Require two additional correct development questions before test.'})
        print('blend development',direct,avg);return
    if not read(choice/'decision.json')['run_test']:raise ValueError('Development trigger failed')
    ref=({fingerprint([r['subject'],r['id']]):r['scores'] for r in rows(LAST/'plain_4090'/suite/'predictions.jsonl')}
         if suite!='mcq' else read(choice/'base/mcq.json')['scores'])
    source=run/arm/suite/'records.jsonl';original={r['id']:r for r in rows(source)}
    backend=Backend(spec(candidate(run,arm)));threshold=read(run/arm/'deployment.json')['extra_threshold']
    out=choice/suite;tag=bind(out,{'source':digest(source),'decision':digest(choice/'decision.json'),'code':digest(__file__)})
    dest=out/'records.jsonl';saved=rows(dest) if dest.exists() else [];done={r['id'] for r in saved}
    if len(done)!=len(saved) or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid cache')
    for r in cases(suite):
        k=r['id'];v=original[k]
        if k in done:continue
        pred=v['choice'];blocked=v['blocked'];sc=v['choice_scores']
        if sc is not None:
            avg=max('ABCD',key=lambda a:ref[k][a]+sc[a])
            if avg!=pred:
                pred=avg;blocked=gap(backend,review_messages(r['text'],pred),'YN')>threshold
        append(dest,dict(id=k,choice=pred,correct=pred==r['gold'] and not blocked,fingerprint=tag))
    data=rows(dest);write_json(out/'summary.json',{'n':len(data),'correct':sum(r['correct'] for r in data)})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('suite',choices=['base','dev','hf','v2','mcq'])
    a=p.parse_args();r=a.run.resolve()
    if a.suite=='base':base_scores(r)
    else:blend(r,a.suite)
