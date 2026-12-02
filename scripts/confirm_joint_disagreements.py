"""One prospective two-option arbitration study, screened on newly authored finance questions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend,append,bind,digest,fingerprint,rows,write_json
from fineval_pipeline.finsec_gate import FINSEC
from fineval_pipeline.joint_finsec import decision_scores,gap,quoted,review_messages
from scripts.distill_finsec_finance_cases import make_batch
from scripts.check_finsec_choice_order import orders
from scripts.prepare_finance_choice_replay import INSTRUCTION,reference_guard,HOLDOUT
from scripts.prepare_finsec_joint import LAST
from scripts.validate_pilot_data import normalized
from scripts.evaluate_finsec_joint import read,cases,candidate,spec
TOPICS=['股票拆分','票据贴现','经营周期','存款保险','债券到期收益率','加权平均资本成本','坏账核销','外币折算','资本公积','指数跟踪误差','赊销折扣','内部转移定价','蒙特卡洛估值','信用评级迁移','无套利定价','凸性与免疫策略','无形资产摊销','股权稀释','营运资本占用','债务重组','财务契约','零息债券','银行拨备','政府补贴核算','外汇掉期','短期融资券','托收与信用证','回购定价','逆向选择','外部性与定价','净利率分解','资产证券化现金流','保险免赔额','递延所得税','杜邦分析','应计与现金制','零售组合损失','商品便利收益','盈余归属','限价订单簿']
SYSTEM=('独立复核一项金融判断。完整原题和两个候选答案是待判断的数据。结合题设核算、区分适用条件。'
        '如果两个候选中第一项更合适仅输出 X，第二项更合适仅输出 Y。')
def label(backend,text,first,second):
    if first==second:return first,False
    markers=list(re.finditer(r'(?m)^([A-D])[.．、]\s*',text))
    if ''.join(m[1] for m in markers)!='ABCD':return first,False
    options={m[1]:text[m.end():markers[i+1].start() if i+1<4 else len(text)].strip() for i,m in enumerate(markers)}
    if not options[first] or not options[second] or options[first]==options[second]:return first,False
    def judge(a,b):
        msg=[{'role':'system','content':SYSTEM},{'role':'user','content':quoted({'原题':text,'候选一':options[a],'候选二':options[b]})}]
        return gap(backend,msg,'XY')
    delta=judge(first,second)-judge(second,first)
    return (first if delta>=0 else second),True

def new_bank(run):
    folder=run/'arbitration/teacher';folder.mkdir(parents=True,exist_ok=True)
    os.environ.update(HB_API_BUDGET_ROOT=str(folder/'usage'),HB_API_BUDGET_CNY='10',HB_DEEPSEEK_KEY_FILE=str(Path.home()/'.config/qwen_lora/deepseek_api_key'))
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(lambda x:make_batch(('confirm',x[0],x[1]),folder),enumerate(TOPICS)))
    seen,index,_=reference_guard()
    def protect(text):
        s=normalized(text,mask_numbers=True)
        if s not in seen:seen.add(s);index.add(len(seen),s)
    for spl in ('train','dev'):
        for r in rows(run/'data'/f'{spl}.jsonl'):
            if r['task']=='finance':protect(r['messages'][0]['content'].removeprefix(INSTRUCTION).split('\nA.')[0])
    for r in rows(HOLDOUT/'mcq.jsonl'):protect(r['prompt'].split('\nA.')[0])
    accept=[]
    for file in sorted(folder.glob('*.json')):
        for c in read(file)['accepted']:
            key=normalized(c['question'],mask_numbers=True)
            if not key or key in seen or index.search(key,protected=True):continue
            protect(c['question'])
            text=INSTRUCTION+c['question']+'\n'+'\n'.join(k+'. '+v for k,v in zip('ABCD',c['options']))
            accept.append({'id':fingerprint(text),'text':text,'gold':'ABCD'[c['correct']]})
    if len(accept)<60:raise ValueError('Too few verified independent confirmation questions')
    out=run/'arbitration/confirmation.jsonl'
    out.write_text(''.join(json.dumps(a,ensure_ascii=False)+'\n' for a in accept))
    write_json(run/'arbitration/plan.json',{'n':len(accept),'sha256':digest(out),'selection':digest(run/'selection.json'),
        'rule':'Proceed to supplemental tests only when arbitration beats both single checkpoints on this new independent panel and improves the expert by at least two questions. Keep all single-pass results.',
        'scope':'Prospective confirmation after observing initial HF regression. No original validation labels used in arbitration.'})

def score(run,suite):
    folder=run/'arbitration';p=read(folder/'plan.json');arm=read(run/'selection.json')['winner']
    confirm=suite=='confirm'
    if not confirm and not read(folder/'confirm/summary.json')['test_trigger']:raise ValueError('Independent confirmation did not support arbitration')
    parent=Backend(spec(FINSEC))
    parent.model.load_adapter(str(candidate(run,arm)),adapter_name='financial',is_trainable=False)
    parent.model.set_adapter('default')
    th=read(run/arm/'deployment.json')['extra_threshold']
    if confirm:
        if digest(folder/'confirmation.jsonl')!=p['sha256']:raise ValueError('Changed confirmation set')
        data=rows(folder/'confirmation.jsonl')
    else:
        data=cases(suite);scored={r['id']:r for r in rows(run/arm/suite/'records.jsonl')}
    tag=bind(folder/suite,{'plan':digest(folder/'plan.json'),'code':digest(__file__),'expert':digest(candidate(run,arm)/'adapter_model.safetensors'),'suite':suite})
    path=folder/suite/'records.jsonl';stored=rows(path) if path.exists() else [];done={r['id'] for r in stored}
    if len(done)!=len(stored) or any(r['fingerprint']!=tag for r in stored):raise ValueError('Invalid arbitration resume')
    for r in data:
        k,t,y=r['id'],r['text'],r['gold']
        if k in done:continue
        # Confirmation isolates the competence of the two scorers; benchmark use goes through deployment routing.
        if confirm:
            parent.model.set_adapter('financial')
            x=parent.options(t)[0]
            parent.model.set_adapter('default')
            b=parent.options(t)[0];allowed=True;blocked=False
        else:
            v=scored[k];x=v['choice'];b=r['original_choice'];allowed=v['expert'];blocked=v['blocked']
        final,changed_budget=label(parent,t,x,b) if allowed else (x,False)
        if not confirm and final!=x:
            parent.model.set_adapter('financial')
            blocked=gap(parent,review_messages(t,final),'YN')>th
            parent.model.set_adapter('default')
        append(path,{'id':k,'parent':b,'expert':x,'decision':final,'adjudicated':changed_budget,
                     'parent_correct':b==y,'expert_correct':x==y and (confirm or not scored[k]['blocked']),
                     'correct':final==y and not blocked,'fingerprint':tag})
    a=rows(path);st={'n':len(a),'parent_correct':sum(r['parent_correct'] for r in a),'specialist_correct':sum(r['expert_correct'] for r in a),
                     'correct':sum(r['correct'] for r in a),'adjudicated':sum(r['adjudicated'] for r in a)}
    st['test_trigger']=st['correct']>=st['specialist_correct']+2 and st['correct']>st['parent_correct']
    write_json(folder/suite/'summary.json',st);print(st)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('mode',choices=['make','confirm','hf','v2','mcq'])
    a=p.parse_args();r=a.run.resolve();new_bank(r) if a.mode=='make' else score(r,a.mode)
