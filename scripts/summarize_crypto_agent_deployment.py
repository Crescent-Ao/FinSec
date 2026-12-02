"""Recompute the same frozen audit cohorts and verify the real Pi tool traces."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PANELS={'holdout_82':'stage2_agent_holdout_20261107_v1','crypto_22':'crypto_audit','java_45':'cryptoapi_basic_20261127'}
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.open() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(run):
    baseline=run/'baseline';current=run/'revised_pi_final'
    out={'scope':'Final safety-enhanced FinSec SFT41, same A100 inference instance. Code audit only; old fixed evidence pipeline vs new actual Pi dispatch and source-bound local model review. Framework bundles differ in retrieval and prompt preprocessing as recorded. Concurrent training affects latency.',
         'datasets':{},'external_llm_calls':0}
    bplan=read(baseline/'plan.json');cplan=read(current/'plan.json')
    if bplan['identity']!=cplan['identity']:raise ValueError('Different model weights')
    if cplan['audit_workflow']!='pi-react' or cplan['max_output_tokens_per_request'] is not None:raise ValueError('Wrong tested workflow or token limits')
    out['identity']=cplan['identity'];out['framework_plans']={k:{'file':str(p/'plan.json'),'sha256':sha(p/'plan.json')} for k,p in [('old',baseline),('new',current)]}
    out['validated_report_origins']={}
    for label,where in [('old',baseline),('new',current)]:
        summary=read(where/'summary.json')
        for name,folder in PANELS.items():
            data=ROOT/'evaluation_data'/folder/'cases.jsonl';truth={r['id']:r for r in rows(data)}
            file=where/('evidence_'+name+'.jsonl');records=rows(file)
            if len(records)!=len(truth) or {r['id'] for r in records}!=set(truth):raise ValueError('Incomplete cohort')
            tp=fp=fn=tn=0
            for r in records:
                c=truth[r['id']]
                if name=='java_45':
                    flag=bool(r['findings']);pos=c['positive']
                    tp+=int(flag and pos);fp+=int(flag and not pos);fn+=int(not flag and pos);tn+=int(not flag and not pos)
                else:
                    actual={(x['rule_id'],x['line']) for x in r['findings']}
                    expected={(x['rule_id'],x['line']) for x in c['expected']}
                    tp+=len(actual&expected);fp+=len(actual-expected);fn+=len(expected-actual)
            st=summary['evidence'][name]
            if [st[k] for k in ('tp','fp','fn','tn')]!=[tp,fp,fn,tn]:raise ValueError('Incorrect raw counts')
            f1=2*tp/max(1,2*tp+fp+fn)
            if abs(f1-st['f1'])>1e-12:raise ValueError('Incorrect F1')
            out['datasets'].setdefault(name,{'data_sha256':sha(data)})[label]=dict(st,predictions_sha256=sha(file))
            if label=='new':
                traces=rows(where/('agent_'+name+'.jsonl'))
                if len(traces)!=len(truth) or {r['id'] for r in traces}!=set(truth):raise ValueError('Missing actual Pi execution traces')
                origin={}
                for t in traces:
                    result=t.get('result',{})
                    key=result.get('output_origin','failed')
                    origin[key]=origin.get(key,0)+1
                    if key=='source_bound_local_model_review':
                        tool=next(x for x in result['trace'] if x.get('name')=='review_file' and not x['result'].get('error'))
                        body=tool['result']
                        original=truth[t['id']]['source'] if name=='java_45' else truth[t['id']]['code']
                        if body['source_sha256']!=hashlib.sha256(original.encode()).hexdigest():raise ValueError('Source identity mismatch')
                        confirmed={(x['rule_id'],x['line']) for x in body['decisions'] if x['accepted']}
                        if not {(f['rule_id'],f['line']) for f in t['findings']}<=confirmed:raise ValueError('Unconfirmed reported finding')
                out['validated_report_origins'][name]=origin
    (run/'comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    for panel,arms in out['datasets'].items():
        print(panel,[(name,arms[name]['f1'],arms[name]['forwards'],arms[name].get('format_failures')) for name in ['old','new']])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);main(p.parse_args().run.resolve())
