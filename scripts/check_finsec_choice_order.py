"""Secondary option-order sensitivity experiment; preserve single-order primary scores."""
import argparse
import json
import re
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend,append,bind,digest,rows,write_json
from fineval_pipeline.finsec_gate import FINSEC
from fineval_pipeline.joint_finsec import review_messages,gap
from scripts.prepare_finance_choice_replay import DEPENDENT
LABELS='ABCD'

def orders(text):
    markers=list(re.finditer(r'(?m)^([A-D])[.．、]\s*',text))
    if ''.join(m[1] for m in markers)!=LABELS:return []
    prefix=text[:markers[0].start()]
    opts=[text[m.end():markers[i+1].start() if i+1<len(markers) else len(text)].strip() for i,m in enumerate(markers)]
    if not all(opts) or any(DEPENDENT.search(o) or re.search(r'\b(?:above|below)\b|均不正确|都不正确|下列选项[ABCD]|[ABCD]选项',o,re.I) for o in opts):return []
    if re.search(r'(?:选项|答案)[ABCD](?:与|和|、|项)|(?:option|choice)\s+[A-D]\b',prefix,re.I):return []
    return [prefix+'\n'.join(f'{LABELS[j]}. {opts[(j+i)%4]}' for j in range(4)) for i in range(4)]

def choose(backend,text):
    seq=orders(text)
    pred,scores=backend.options(text)
    if not seq:return pred,pred,False
    summed=[scores[c] for c in LABELS]
    for i in range(1,4):
        _,s=backend.options(seq[i])
        for j,c in enumerate(LABELS):summed[(j+i)%4]+=s[c]
    return pred,LABELS[max(range(4),key=summed.__getitem__)],True

def evaluate(run,stage,name):
    from scripts.evaluate_finsec_joint import cases,candidate,read,spec
    winner=read(run/'selection.json')['winner']
    adapter=FINSEC if name=='parent' else candidate(run,winner);model=Backend(spec(adapter))
    if stage=='dev':
        data=[(r['id'],r['messages'][0]['content'],r['gold'],True,False,0,None) for r in rows(run/'data/dev.jsonl') if r['task']=='finance']
    else:
        if not read(run/'choice_order/decision.json')['test_secondary']:raise ValueError('Development trigger not met')
        f=run/'routes'/stage/'records.jsonl';routing={r['id']:r['expert'] for r in rows(f)}
        data=[(r['id'],r['text'],r['gold'],routing[r['id']],r['previous_block'],r['risk'],r['original_choice']) for r in cases(stage)]
    out=run/'choice_order'/name/stage;tag=bind(out,{'model':digest(adapter/'adapter_model.safetensors'),'selection':digest(run/'selection.json'),'panel':stage,'script':digest(__file__)})
    path=out/'records.jsonl';saved=rows(path) if path.exists() else [];done={r['id'] for r in saved}
    if len(done)!=len(saved) or not done<={v[0] for v in data} or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid order cache')
    threshold=read(run/winner/'deployment.json')['extra_threshold']
    for k,text,gold,expert,previous,risk,original in data:
        if k in done:continue
        direct,averaged,eligible=choose(model,text) if expert else (original,original,False)
        blocked=previous
        if stage!='dev' and not blocked and name!='parent' and (expert or risk>0):
            blocked=gap(model,review_messages(text,averaged),'YN')>threshold
        append(path,{'id':k,'direct':direct,'aggregated':averaged,'eligible':eligible,'correct':averaged==gold and not blocked,
                     'direct_correct_before_review':direct==gold,'blocked':blocked,'fingerprint':tag})
    a=rows(path);s={'n':len(a),'correct':sum(r['correct'] for r in a),'direct_correct_before_review':sum(r['direct_correct_before_review'] for r in a),
        'eligible':sum(r['eligible'] for r in a),'scope':'Supplemental four-rotation option scoring; different inference budget from primary.'}
    write_json(out/'summary.json',s);print(stage,name,s)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('stage',choices=['dev','hf','v2','mcq','freeze'])
    p.add_argument('--model',choices=['parent','winner'],default='winner');a=p.parse_args();r=a.run.resolve()
    if a.stage=='freeze':
        s=read(r/'choice_order/winner/dev/summary.json');write_json(r/'choice_order/decision.json',{'test_secondary':s['correct']-s['direct_correct_before_review']>=2,
            'rule':'Evaluate supplemental four-order inference only if it gains at least two development questions before test.'})
    else:evaluate(r,a.stage,a.model)
