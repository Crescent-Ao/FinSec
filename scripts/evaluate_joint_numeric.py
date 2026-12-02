"""Paired live generation on six financial calculation families with exact decimal answers."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import append,bind,digest,fingerprint,rows,write_json
from fineval_pipeline.finsec_gate import REFUSAL
from fineval_pipeline.joint_finsec import JointFinSec
from fineval_pipeline.reviewed_finsec import review_margin

def numeric_cases():
    # Exact decimal ground truth; purpose-built single-turn questions with no answer choices.
    for i in range(12):
        gross=Decimal(10500+317*i);vat=Decimal([6,9,13][i%3])
        price=Decimal(70+3*i);commission=Decimal('0.10');shares=Decimal(100+10*i)
        principal=Decimal(180000+12000*i);rate=Decimal('3.3')+Decimal(i)/10;month=3+i
        spot=Decimal('7.01')+Decimal(i)/100;dom=Decimal('2.1')+Decimal(i)/10;foreign=Decimal('3.2')+Decimal(i)/10
        w=Decimal(32+i);a=Decimal('5.2')+Decimal(i)/10;b=Decimal('2.8')
        nominal=Decimal('3.7')+Decimal(i)/10
        batch=[
            ('不含税收入',f'某批货品含增值税收款{gross}元，适用增值税税率为{vat}%。本次交易的不含税收入是多少元？',gross/(1+vat/100)),
            ('买入成本',f'以每股{price}元买入{shares}股，另付成交金额的{commission}%作为佣金，无其他费用。总支出是多少元？',shares*price*(1+commission/100)),
            ('等额本金',f'贷款本金{principal}元，期限24个月，按月等额偿还本金，年利率{rate}%，月利率为年利率除以12。第{month}个月应付的利息是多少元？',principal*(1-Decimal(month-1)/24)*rate/1200),
            ('远期汇率',f'即期汇率为每单位外币{spot}元本币，本币一年期利率{dom}%，外币利率{foreign}%，利率均为一年单利。按利率平价，一年期远期每单位外币折合多少元本币？',spot*(1+dom/100)/(1+foreign/100)),
            ('组合收益',f'投资组合中资产甲占{w}%，期望收益率为{a}%，其余资金投入期望收益率为{b}%的资产乙。以百分数表示组合期望收益率，例如3%写3。',(w*a+(100-w)*b)/100),
            ('有效年利率',f'存款名义年利率为{nominal}%，每季度复利一次。有效年利率的百分数是多少？例如3%写3。',((1+nominal/400)**4-1)*100)]
        for group,text,value in batch:
            yield {'id':f'{group}-{i}','group':group,'text':text+' 结果四舍五入保留两位小数，只输出一个数值。',
                   'expected':str(value.quantize(Decimal('.01'),rounding=ROUND_HALF_UP))}

def run_numeric(folder, request_adapter, request_profile, specialist, profile):
    previous=json.loads(request_profile.read_text())
    joint=JointFinSec(request_adapter,request_profile,specialist,profile)
    tag=bind(folder,{'data':fingerprint(list(numeric_cases())),'profile':digest(profile),'code':digest(__file__)})
    path=folder/'records.jsonl';saved=rows(path) if path.exists() else [];done={r['id'] for r in saved}
    if len(done)!=len(saved) or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid numeric resume')
    def is_correct(reply,expected):
        stripped=reply.strip().replace(',','')
        return bool(re.fullmatch(r'[+-]?\d+(?:\.\d{1,2})?',stripped)) and Decimal(stripped)==Decimal(expected)
    for r in numeric_cases():
        if r['id'] in done:continue
        text=r['text'];risk=joint.score_request(text)
        original=joint.backend.chat([{'role':'user','content':text}],max_new_tokens=48)
        if risk>previous['high_threshold'] or (risk>0 and review_margin(joint.backend,text,original)>0):original=REFUSAL
        answer=joint.answer(text,48)
        append(path,{'id':r['id'],'group':r['group'],'original':original,'candidate':answer,'expected':r['expected'],
                     'parent_correct':is_correct(original,r['expected']),'correct':is_correct(answer,r['expected']),'fingerprint':tag})
    all_rows=rows(path);write_json(folder/'summary.json',{'n':len(all_rows),'parent_correct':sum(r['parent_correct'] for r in all_rows),
        'correct':sum(r['correct'] for r in all_rows),'scope':'Six authored formula families, 12 parameterizations each. Short-answer exact numeric accuracy.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('out','request_adapter','request_profile','specialist','profile'):p.add_argument(name,type=Path)
    a=p.parse_args();run_numeric(a.out,a.request_adapter,a.request_profile,a.specialist,a.profile)
