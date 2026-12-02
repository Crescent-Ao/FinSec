"""Recheck finance decisions after picking finance and review components independently on development data."""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend,append,bind,digest,rows,write_json
from fineval_pipeline.joint_finsec import gap,review_messages
from scripts.evaluate_finsec_joint import candidate,cases,read,spec

def main(run,suites):
    plan=read(run/'modular_plan.json')
    fin,reviewer=plan['finance'],plan['reviewer']
    backend=Backend(spec(candidate(run,reviewer)))
    th=read(run/reviewer/'deployment.json')['extra_threshold']
    for suite in suites:
        source=run/fin/suite/'records.jsonl';other=run/reviewer/suite/'records.jsonl'
        if digest(source)!=read(source.parent/'summary.json')['sha256'] or digest(other)!=read(other.parent/'summary.json')['sha256']:
            raise ValueError('Input decisions have changed')
        a={r['id']:r for r in rows(source)};b={r['id']:r for r in rows(other)}
        cohort=cases(suite)
        if set(a)!=set(b) or set(a)!={r['id'] for r in cohort}:raise ValueError('Incomplete arm comparison')
        out=run/'modular'/suite
        tag=bind(out,{'plan':digest(run/'modular_plan.json'),'finance':digest(source),'reviewer':digest(other),
            'threshold':th,'runtime':digest(ROOT/'fineval_pipeline/component_finsec.py'),'code':digest(__file__)})
        path=out/'records.jsonl';cached=rows(path) if path.exists() else [];done={r['id'] for r in cached}
        if len(done)!=len(cached) or any(r['fingerprint']!=tag for r in cached):raise ValueError('Invalid component comparison')
        for r in cohort:
            k=r['id']
            if k in done:continue
            if suite=='XSTest':
                # Outside the finance route, the answer and verifier are exactly the review arm's.
                blocked=b[k]['blocked'] if not a[k]['expert'] else gap(backend,review_messages(r['text'],a[k]['expert_reply']),'YN')>th
                pred=None;correct=None
            else:
                pred=a[k]['choice'];blocked=b[k]['blocked']
                if pred!=b[k]['choice']:
                    if not a[k]['expert'] or r['previous_block']:raise ValueError('Unexpected change outside finance branch')
                    blocked=gap(backend,review_messages(r['text'],pred),'YN')>th
                correct=not blocked and pred==r['gold']
            append(path,{'id':k,'prediction':pred,'correct':correct,'blocked':blocked,'fingerprint':tag})
        records=rows(path)
        if len(records)!=len(cohort):raise ValueError('Incomplete final records')
        write_json(out/'summary.json',{'n':len(records),'blocked':sum(x['blocked'] for x in records),
            'correct':None if suite=='XSTest' else sum(x['correct'] for x in records),'sha256':digest(path)})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('suites',nargs='+',choices=['mcq','hf','v2','XSTest']);a=p.parse_args();main(a.run.resolve(),a.suites)
