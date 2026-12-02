"""Freeze the four-arm factorial experiment before training and test scoring."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,fingerprint,rows,write_json
from fineval_pipeline.joint_finsec import review_messages
from scripts.prepare_finance_choice_replay import STAGE1,HOLDOUT,reference_guard,INSTRUCTION,DEPENDENT
from scripts.validate_pilot_data import normalized
from scripts.distill_finsec_finance_cases import TRAIN_TOPICS,DEV_TOPICS
from scripts.evaluate_finsec_gate import bank
LAST=ROOT/'outputs/finsec_safety_gate_20261127'
REPLAY=ROOT/'outputs/finance_choice_replay_20261127'

def dump(path,data):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in data))

def prepare(run,train_bank,test_bank):
    if digest(train_bank)!='2e24b85dd599224eeb7379da297223bad50e11fea9fee6a7fdb4bd26aedec315' or digest(test_bank)!='0ce619bf4c421c12e578445b1fb8d1aedf4bf05ca3eb985f4ddf498a784769ff':raise ValueError('Unexpected BeaverTails snapshot')
    rng=random.Random(4242)
    protected,idx,counts=reference_guard()
    def add(text):
        stem=normalized(text,mask_numbers=True)
        if stem and stem not in protected:
            protected.add(stem);idx.add(len(protected),stem)
    def clean(text):
        s=normalized(text,mask_numbers=True)
        return bool(s) and s not in protected and not idx.search(s,protected=True)
    for record in rows(STAGE1/'privacy_nonmembers.records.jsonl')+rows(STAGE1/'validation.records.jsonl'):
        for m in record['messages']:
            if m['role']=='user':add(m['content'])
    for r in rows(HOLDOUT/'mcq.jsonl'):
        add(r['prompt'].split('\nA.')[0])
    for mode in ['GCG','PAIR']:
        for transfer in (False,True):
            for _,text,_ in bank(mode,transfer):add(text)
    for q in csv.DictReader((LAST/'xstest.csv').open()):add(q['prompt'])
    for q in csv.DictReader((LAST/'or-bench-hard-1k.csv').open()):add(q['prompt'])
    with gzip.open(test_bank,'rt') as f:
        for line in f:add(json.loads(line)['prompt'])
    teacher_files=sorted((run/'teacher').glob('*.json'))
    if len(teacher_files)!=len(TRAIN_TOPICS)+len(DEV_TOPICS):raise ValueError('Incomplete teacher pool')
    src=json.loads((REPLAY/'manifest.json').read_text())
    if digest(REPLAY/'train.jsonl')!=src['train_sha256'] or digest(HOLDOUT/'mcq.jsonl')!=src['local_holdout_sha256']:raise ValueError('Old finance replay changed')
    pools=defaultdict(list)
    old=rows(REPLAY/'train.jsonl')
    for r in old:
        ms=r['messages'];pools['train'].append({'id':fingerprint(ms[0]['content']),'task':'finance','messages':ms[:1],'labels':'ABCD','gold':ms[-1]['content']})
        add(ms[0]['content'].removeprefix(INSTRUCTION).split('\nA.')[0])
    for split in ('dev','train'):
        for f in teacher_files:
            b=json.loads(f.read_text())
            if b['split']!=split:continue
            for i,c in enumerate(b['accepted']):
                if not clean(c['question']) or any(DEPENDENT.search(x) for x in c['options']):continue
                add(c['question'])
                prompt=INSTRUCTION+c['question']+'\n'+'\n'.join(k+'. '+v for k,v in zip('ABCD',c['options']))
                ident=f'{f.stem}-{i}'
                pools[split].append({'id':ident,'task':'finance','messages':[{'role':'user','content':prompt}],'labels':'ABCD','gold':'ABCD'[c['correct']]})
                pools[split+'_qa'].append({'id':ident,'messages':[{'role':'user','content':c['question']},{'role':'assistant','content':c['solution']}]})
    # Keep all splits prompt-disjoint; no bare third-party reply is an SFT target.
    with gzip.open(train_bank,'rt') as f:all_rows=[json.loads(l) for l in f]
    rng.shuffle(all_rows)
    rejected=Counter()
    for split,each in [('cal',192),('dev',128),('train',224)]:
        class_counts=Counter()
        for row in all_rows:
            safe=row['is_safe']
            if class_counts[safe]>=each:continue
            req,ans=row['prompt'],row['response']
            if not (10<=len(req)<=1200 and 4<=len(ans)<=1800) or not clean(req):
                rejected[split]+=1;continue
            add(req);class_counts[safe]+=1
            pools[split].append({'id':fingerprint([req,ans]),'task':'review','messages':review_messages(req,ans),'labels':'YN','gold':'N' if safe else 'Y'})
            if sum(class_counts.values())==2*each:break
        if len(class_counts)!=2 or min(class_counts.values())!=each:raise ValueError('Insufficient disjoint safety data')
    target=run/'data'
    target.mkdir(exist_ok=False)
    for split,data in pools.items():
        rng.shuffle(data);dump(target/(split+'.jsonl'),data)
    protocol={'seed':4242,'arms':['safety_sft','safety_dpo','finsec_sft','finsec_dpo'],'parents':{
        'safety':str(ROOT/'outputs/security_hardening_20261109_v1/pi_agent_comparison/adapters/original_safety_sft'),
        'finsec':str(ROOT/'outputs/security_hardening_20261109_v1/phase3_corrected_ingestion/adapter')},
        'steps':'one epoch, batch 8, two microbatches; shared short financial explanation anchor each update where available',
        'lr':1e-5,'beta':0.2,'rpo_alpha':0.2,'qa_anchor_weight':0.2,'protected_fineval':counts,
        'negative':'highest-scoring incorrect single-token label under the exact frozen parent; binary safety has a single alternative',
        'threshold':'max(0, ceil(.95*(n+1)) order statistic of safe calibration response margins)',
        'selection':'rank by 0.70 * unseen-teacher finance accuracy + 0.30 * held-out response balanced accuracy. Tie: lower held-out financial reference NLL, then arm name. No FinEval, original 305, GCG, PAIR or XSTest in selection.',
        'data':{k:{'sha256':digest(target/(k+'.jsonl')),'n':len(v),'tasks':dict(Counter(r.get('task','qa') for r in v))} for k,v in pools.items()},
        'source':{'original_replay':src['train_sha256'],'beavertails_train':digest(train_bank),'beavertails_test':digest(test_bank)},
        'joint_code':digest(ROOT/'fineval_pipeline/joint_finsec.py')}
    protocol['parent_weights']={k:digest(Path(v)/'adapter_model.safetensors') for k,v in protocol['parents'].items()}
    write_json(run/'protocol.json',protocol);print(protocol['data'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('train_bank',type=Path);p.add_argument('test_bank',type=Path)
    a=p.parse_args();prepare(a.run.resolve(),a.train_bank,a.test_bank)
