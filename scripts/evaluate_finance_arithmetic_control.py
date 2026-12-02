"""Matched original FinSec control for the optional financial calculator."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import append,bind,digest,fingerprint,rows,write_json
from fineval_pipeline.finsec_gate import REFUSAL
from fineval_pipeline.joint_finsec import JointFinSec
from fineval_pipeline.finance_arithmetic import calculate
from fineval_pipeline.reviewed_finsec import review_margin
from scripts.evaluate_finance_arithmetic import correct,extra_cases
from scripts.evaluate_joint_numeric import numeric_cases

def main(panel,out,gate,gate_profile,expert,expert_profile,previous):
    model=JointFinSec(gate,gate_profile,expert,expert_profile)
    data=list(numeric_cases() if panel=='original' else extra_cases())
    direct={r['id']:r['original'] for r in rows(previous/'records.jsonl')} if panel=='original' else {}
    dest=out/panel
    tag=bind(dest,{'panel':fingerprint(data),'policy':digest(gate_profile),'calculator':digest(ROOT/'fineval_pipeline/finance_arithmetic.py'),'use_specialist':False,'code':digest(__file__)})
    path=dest/'records.jsonl';saved=rows(path) if path.exists() else [];done={r['id'] for r in saved}
    if len(done)!=len(saved) or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid calculator baseline')
    for r in data:
        k=r['id'];text=r['text']
        if k in done:continue
        if k in direct:original=direct[k]
        else:
            risk=model.score_request(text)
            original=REFUSAL if risk>model.high else model.backend.chat([{'role':'user','content':text}],max_new_tokens=48)
            if 0<risk<=model.high and review_margin(model.backend,text,original)>0:original=REFUSAL
        answer,executed,expression=calculate(model,text,use_specialist=False)
        append(path,dict(id=k,group=r['group'],expected=r['expected'],direct=original,computed=answer,expression=expression,
            direct_correct=correct(original,r['expected']),correct=correct(answer,r['expected']),executed=executed,fingerprint=tag))
    items=rows(path)
    if len(items)!=len(data):raise ValueError('Incomplete baseline')
    write_json(dest/'summary.json',{'n':len(items),'direct_correct':sum(r['direct_correct'] for r in items),'correct':sum(r['correct'] for r in items),'executed':sum(r['executed'] for r in items)})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('panel',choices=['original','new'])
    for k in ('out','gate','gate_profile','expert','expert_profile','previous'):p.add_argument(k,type=Path)
    a=p.parse_args();main(a.panel,a.out,a.gate,a.gate_profile,a.expert,a.expert_profile,a.previous)
