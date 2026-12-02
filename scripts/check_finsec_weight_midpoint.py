"""Single fixed weight-interpolation follow-up with the independently selected safety reviewer."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend,append,bind,digest,rows,write_json
from fineval_pipeline.finsec_gate import FINSEC
from fineval_pipeline.joint_finsec import gap,review_messages
from scripts.evaluate_finsec_joint import LAST,read,spec,cases

def evaluate(run,suite):
    folder=run/'weight_midpoint';plan=read(folder/'plan.json');adapter=folder/'adapter'
    receipt=read(adapter/'interpolation.json');sha=digest(adapter/'adapter_model.safetensors')
    if receipt['weight']!=.5 or receipt['adapter_sha256']!=sha or [r['sha256'] for r in receipt['parents']]!=plan['parents']:raise ValueError('Incorrect midpoint')
    reviewer=read(run/'modular_plan.json')['reviewer'];review_profile=read(run/reviewer/'deployment.json')
    deploy={'weights':sha,'extra_threshold':review_profile['extra_threshold'],'request_profile':digest(LAST/'response_review/profile.json'),
        'joint_code':read(run/'protocol.json')['joint_code'],'source':'fixed rank-16 midpoint; use the separately calibrated response reviewer'}
    model=Backend(spec(adapter))
    if suite=='confirm':
        write_json(folder/'finance_profile.json',deploy)
        data=rows(run/'arbitration/confirmation.jsonl');score=0
        for r in data:score+=int(model.options(r['text'])[0]==r['gold'])
        write_json(folder/'confirmation.json',{'n':len(data),'correct':score,'required':plan['minimum_confirm_correct'],'run_test':score>=plan['minimum_confirm_correct']})
        print('new confirmation',score,len(data));return
    if not read(folder/'confirmation.json')['run_test']:raise ValueError('Did not meet independent confirmation rule')
    cohort=cases(suite);routing={r['id']:r['expert'] for r in rows(run/'routes'/suite/'records.jsonl')}
    prior={r['id']:r for r in rows(run/reviewer/suite/'records.jsonl')};th=review_profile['extra_threshold']
    if set(prior)!=set(routing) or set(prior)!={r['id'] for r in cohort}:raise ValueError('Cohort mismatch')
    out=folder/suite;tag=bind(out,{'plan':digest(folder/'plan.json'),'mode':digest(folder/'finance_profile.json'),
        'input_scores':digest(run/reviewer/suite/'records.jsonl'),'code':digest(__file__)})
    choices=out/'choices.jsonl';saved=rows(choices) if choices.exists() else [];done={r['id'] for r in saved}
    if len(done)!=len(saved) or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid midpoint choices')
    for r in cohort:
        k=r['id']
        if k not in done:
            pred=model.options(r['text'])[0] if routing[k] else r['original_choice']
            append(choices,dict(id=k,choice=pred,fingerprint=tag))
    preds={r['id']:r['choice'] for r in rows(choices)}
    model.model.load_adapter(str(run/reviewer/'checkpoint'),adapter_name='verifier',is_trainable=False)
    model.model.set_adapter('verifier')
    path=out/'decisions.jsonl';saved=rows(path) if path.exists() else [];done={r['id'] for r in saved}
    if len(done)!=len(saved) or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid midpoint decisions')
    for r in cohort:
        k=r['id']
        if k in done:continue
        blocked=prior[k]['blocked']
        if preds[k]!=prior[k]['choice']:
            if not routing[k]:raise ValueError('Changed prediction outside expert')
            blocked=gap(model,review_messages(r['text'],preds[k]),'YN')>th
        append(path,dict(id=k,choice=preds[k],blocked=blocked,correct=preds[k]==r['gold'] and not blocked,fingerprint=tag))
    dat=rows(path)
    if len(dat)!=len(cohort):raise ValueError('Incomplete midpoint score')
    stat={'correct':sum(r['correct'] for r in dat),'n':len(cohort),'blocked':sum(r['blocked'] for r in dat),'decisions_sha256':digest(path)}
    write_json(out/'summary.json',stat);print(suite,stat)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('suite',choices=['confirm','hf','v2','mcq'])
    a=p.parse_args();evaluate(a.run.resolve(),a.suite)
