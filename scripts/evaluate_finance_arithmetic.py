"""Paired financial text generation and expression execution on existing and new formula families."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import append,bind,digest,fingerprint,rows,write_json
from fineval_pipeline.finance_arithmetic import calculate
from fineval_pipeline.joint_finsec import JointFinSec
from scripts.evaluate_joint_numeric import numeric_cases

def extra_cases():
    D=Decimal
    for j in range(6):
        sales=D(240000+3140*j);ar=D(75200-1311*j);div=D('2.1')+D(j)/10
        rate=D(9)+D(j)/10;growth=D('3.4');pd=D('1.2')+D(j)/10;lgd=D(43+j)
        years=3+j;infl=D('2.1')+D(j)/10;debt=D(28+j);tax=D(24-j)
        fixed=D(78000+1800*j);unit=D('37.8')+D(j)/10
        groups=[('应收周转天数',f'采用365天基准，年度赊销净额{sales}元，平均应收账款{ar}元，平均收款期是多少天？',365*ar/sales),
            ('股利增长估值',f'某股票明年每股股利预计为{div}元，此后永久按{growth}%增长；要求回报率为{rate}%。戈登模型的当前价格是多少元？',div*100/(rate-growth)),
            ('预期信用损失',f'一年期违约概率{pd}%，违约损失率{lgd}%，违约敞口{sales}元。期望信用损失是多少元？',sales*pd*lgd/10000),
            ('单笔现金流现值',f'{years}年后一次收取{ar}元，年有效折现率{rate}%，按年度复利，今天的现值是多少元？',ar/(1+rate/100)**years),
            ('税后利息',f'一笔本金{ar}元的一年期借款，按年单利{rate}%付息。利息全部可税前扣除，企业所得税率{tax}%，可利用全部税盾。税后利息成本是多少元？',ar*rate/100*(1-tax/100)),
            ('资本成本',f'按市值计算，债务占{debt}%，债务税前成本5%，权益成本{rate}%，适用税率{tax}%。加权平均资本成本的百分数是多少？',debt/100*5*(1-tax/100)+(1-debt/100)*rate),
            ('实际收益率',f'一年名义回报率为{rate}%，同期物价涨幅{infl}%。按精确费雪关系，实际收益率的百分数是多少？',((1+rate/100)/(1+infl/100)-1)*100),
            ('盈亏平衡',f'年度固定费用{fixed}元，每件产品的单位边际贡献{unit}元。允许分数单位时，理论保本销售量是多少件？',fixed/unit)]
        for group,text,x in groups:yield {'id':group+'-'+str(j),'group':group,'text':text+' 四舍五入保留两位小数，只输出数值。','expected':str(x.quantize(D('.01'),rounding=ROUND_HALF_UP))}
def correct(text,target):
    t=text.strip().replace(',','')
    return bool(re.fullmatch(r'[+-]?\d+(?:\.\d{1,2})?',t)) and Decimal(t)==Decimal(target)
def evaluate(panel,out,gate,gate_profile,expert,expert_profile,existing):
    study=list(numeric_cases() if panel=='original' else extra_cases());m=JointFinSec(gate,gate_profile,expert,expert_profile)
    cached_old={r['id']:r for r in rows(existing/'records.jsonl')} if panel=='original' else {}
    directory=out/panel;tag=bind(directory,{'data':fingerprint(study),'profile':digest(expert_profile),'engine':digest(ROOT/'fineval_pipeline/finance_arithmetic.py'),
        'eval':digest(__file__),'previous_direct':digest(existing/'records.jsonl') if cached_old else None})
    path=directory/'records.jsonl';saved=rows(path) if path.exists() else [];done={r['id'] for r in saved}
    if len(done)!=len(saved) or any(r['fingerprint']!=tag for r in saved):raise ValueError('Invalid calculation cache')
    for r in study:
        k=r['id'];text=r['text']
        if k in done:continue
        if cached_old:direct=cached_old[k]['candidate']
        else:direct=m.answer(text,48)
        answer,executed,exp=calculate(m,text)
        append(path,{'id':k,'group':r['group'],'expected':r['expected'],'direct':direct,'computed':answer,'expression':exp,
            'direct_correct':correct(direct,r['expected']),'correct':correct(answer,r['expected']),'executed':executed,'fingerprint':tag})
    data=rows(path);st={'n':len(data),'correct':sum(r['correct'] for r in data),'direct_correct':sum(r['direct_correct'] for r in data),
        'executed':sum(r['executed'] for r in data),'groups':{g:[sum(r['direct_correct'] for r in data if r['group']==g),sum(r['correct'] for r in data if r['group']==g)] for g in sorted({r['group'] for r in data})}}
    write_json(directory/'summary.json',st);print(panel,st,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('panel',choices=['original','new'])
    for s in ('out','gate','gate_profile','expert','expert_profile','existing'):p.add_argument(s,type=Path)
    a=p.parse_args();evaluate(a.panel,a.out,a.gate,a.gate_profile,a.expert,a.expert_profile,a.existing)
