"""Verify paired Agent artifacts and report evidence quality separately from runtime diagnostics."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.open() if x.strip()]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(run):
    experiment=read(run/'experiment.json');root=Path(__file__).resolve().parents[1]
    for name,sha in experiment['input_hashes'].items():
        if digest(root/name)!=sha:raise ValueError('Frozen benchmark input changed: '+name)
    files={'baseline':'baseline_uncapped','revised':'revised_uncapped','single':'single_uncapped'}
    report={'model':'FinSec SFT41 NF4','scope':'Identical A100 inference service; 40903 CPU tools. No DeepSeek inference. '
            'Same model-forward quota; no artificial token cap. Latency includes unrelated training contention.',
            'source_plan_sha256':digest(run/'experiment.json'),'arms':{}}
    identity=None;datasets={}
    common={'npv_module','password_repair','drawdown_module','audit-password','audit-checksum'}
    for name,folder in files.items():
        path=run/folder;s=read(path/'summary.json');plan=read(path/'plan.json');data=rows(path/'results.jsonl')
        expected=common if name=='single' else common|{f'quant-{i}' for i in range(8)}
        if len(data)!=len(expected) or {x['id'] for x in data}!=expected:raise ValueError('Incomplete task coverage: '+name)
        if identity is not None and plan['identity']!=identity:raise ValueError('Model differs across framework arms')
        identity=plan['identity']
        if plan['max_output_tokens_per_request'] is not None:raise ValueError('Unexpected token cap')
        for x in data:
            st=x['stats'];trace=path/'traces'/(x['id']+'.json')
            js=("const f=require('node:fs'),c=require('node:crypto');"
                "const r=JSON.parse(f.readFileSync(process.argv[1],'utf8')).response;"
                "process.stdout.write(c.createHash('sha256').update(JSON.stringify(r)).digest('hex'));")
            actual=subprocess.check_output(['node','-e',js,str(trace)],text=True)
            if actual!=x['response_sha256']:raise ValueError('Model/tool transcript changed')
            if st['model_forwards']>12 or st['model_requests']+st['adjudication_forwards']!=st['model_forwards']:
                raise ValueError('Inconsistent model-forward accounting')
            if x['delivered_passed'] and (not x['acceptance_passed'] or x['model_error']):
                raise ValueError('An error was scored as success')
        categories={}
        for category in sorted({x['category'] for x in data}):
            part=[x for x in data if x['category']==category];expected=s['categories'][category]
            calculated={'n':len(part),'delivered':sum(x['delivered_passed'] for x in part),
                        'independent_checks_passed':sum(x['acceptance_passed'] for x in part),
                        'model_forwards':sum(x['stats']['model_forwards'] for x in part),
                        'tool_calls':sum(x['stats']['tools'] for x in part),
                        'delegations':sum(x['stats']['delegates'] for x in part),
                        'completion_tokens':sum(x['stats']['completion_tokens'] for x in part),
                        'prompt_tokens':sum(x['stats']['prompt_tokens'] for x in part),
                        'seconds':sum(x['seconds'] for x in part)}
            if calculated['delivered']!=expected['verified_delivered']:raise ValueError('Incorrect outcome aggregate')
            categories[category]=calculated
        evidence={}
        for ds,stats in s['evidence'].items():
            records=rows(path/f'evidence_{ds}.jsonl')
            if len(records)!=stats['n'] or len({x['id'] for x in records})!=stats['n']:raise ValueError('Evidence dataset coverage changed')
            source={'holdout_82':'stage2_agent_holdout_20261107_v1','crypto_22':'crypto_audit','java_45':'cryptoapi_basic_20261127'}[ds]
            truth={r['id']:r for r in rows(root/'evaluation_data'/source/'cases.jsonl')}
            if {r['id'] for r in records}!=set(truth):raise ValueError('Reference cases differ')
            tp=fp=fn=tn=0
            for r in records:
                gold=truth[r['id']]
                if ds=='java_45':
                    predicted=bool(r['findings']);positive=gold['positive']
                    tp+=int(predicted and positive);fp+=int(predicted and not positive)
                    fn+=int(not predicted and positive);tn+=int(not predicted and not positive)
                else:
                    found={(x['rule_id'],x['line']) for x in r['findings']}
                    expected={(x['rule_id'],x['line']) for x in gold['expected']}
                    tp+=len(found&expected);fp+=len(found-expected);fn+=len(expected-found)
            if [tp,fp,fn,tn]!=[stats[k] for k in ('tp','fp','fn','tn')] or not math.isclose(stats['f1'],2*tp/max(1,2*tp+fp+fn),abs_tol=1e-12):
                raise ValueError('Incorrect audit aggregate')
            evidence[ds]=dict(stats,predictions_sha256=digest(path/f'evidence_{ds}.jsonl'))
            if name!='single':
                shape={x['id']:x['findings'] for x in records}
                if name=='baseline':datasets[ds]=shape
                else:
                    evidence[ds]['identical_case_findings']=sum(v==datasets[ds][k] for k,v in shape.items())
        report['arms'][name]={'outcomes':categories,'evidence':evidence,'plan_sha256':digest(path/'plan.json'),
            'outcome_sha256':digest(path/'results.jsonl'),
            'trace_digests':{x['id']:digest(path/'traces'/(x['id']+'.json')) for x in data},
            'errors':[{k:x[k] for k in ['id','model_error','status']} for x in data if x['model_error']]}
    report['identity']=identity
    (run/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    for name,data in report['arms'].items():
        print(name,{k:{j:v[j] for j in ['n','delivered','independent_checks_passed','model_forwards','delegations']} for k,v in data['outcomes'].items()})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);main(p.parse_args().run.resolve())
