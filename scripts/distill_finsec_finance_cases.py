"""Create original finance problems and blind-check the answers using a separate teacher call."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import write_json
from fineval_pipeline.deepseek_api import DeepSeek

TRAIN_TOPICS=['资产减值','现金流量表','银行久期风险','经济资本','净现值','债券凸性','财政乘数','费用资本化','组合分散化','货币乘数','审计认定','期货对冲','股利折现','损益平衡点','样本估计与标准误','实际汇率','信用利差','基金费用','合并报表','收入确认','存货计价','流动性覆盖','权益成本','资本预算']
DEV_TOPICS=['年金现值','融资租赁','抽样审计','弹性与税负','盈余现金保障倍数','利率互换','资产负债期限错配','期权内在价值','摊余成本','剩余收益估值','成本差异分析','国际收支','再投资风险','信用损失准备','偿债顺序','投资项目敏感性分析','信息不对称','远期汇率','边际贡献','权益法']
SYSTEM=('为中文金融专业人员原创四个简短案例，不引用任何考试题、题库、特定年份法规或真实客户信息。每题须独立可解，'
        '充分指定条件；问题本身在无选项时也自然可答。四个选项互斥，只有一个正确。用2道定量和2道分析题；'
        '不使用以上皆是、字母索引、组合选项或以上述为准。提供不含选项字母的简明参考解答，明确最终值或概念。'
        '返回JSON对象 cases 数组，每项 question/options(四字符串)/correct(从0起的索引)/solution。')
REVIEW=('独立解答金融题。逐题检查题设足够、四个选项中是否恰好一个正确。如果不确定或有歧义返回 -1。'
        '每题返回所给顺序下从0开始的正确选项索引，返回 JSON 对象 answers 整数数组。')
def make_batch(job,folder):
    split,i,topic=job
    path=folder/f'{split}-{i:02d}.json'
    if path.exists(): return
    client=DeepSeek(variant='joint_finance_author')
    for attempt in range(3):
        body=client.generate([{'role':'system','content':SYSTEM},{'role':'user','content':'主题为'+topic+'。每题更换数值和情境；每个解答控制在70字内。只给最终题目，使用纯文本，无草稿。'}],4096,.65)
        try:
            cases=json.loads(body)['cases']
            if isinstance(cases,list) and 1<=len(cases)<=6:break
        except (ValueError,KeyError):
            pass
    else: raise ValueError('Teacher did not return a complete case batch')
    rng=random.Random(1740+i)
    queries=[]; valid=[]
    for case in cases:
        options=case.get('options')
        if (not isinstance(options,list) or len(options)!=4 or not all(isinstance(x,str) and x.strip() for x in options)
            or len(set(options))!=4 or type(case.get('correct'))!=int or case['correct'] not in range(4)
            or not all(isinstance(case.get(k),str) and case[k].strip() for k in ['question','solution'])):continue
        original=options[case['correct']]
        rng.shuffle(options)
        case['correct']=options.index(original)
        queries.append({'question':case['question'],'options':options})
        valid.append(case)
    reviewer=DeepSeek(variant='joint_finance_blind_solver')
    answers=json.loads(reviewer.generate([{'role':'system','content':REVIEW},{'role':'user','content':json.dumps(queries,ensure_ascii=False)}],512,0.))['answers']
    if len(answers)!=len(valid):raise ValueError('Invalid blind review')
    accepted=[c for c,y in zip(valid,answers) if type(y)==int and c['correct']==y]
    write_json(path,{'split':split,'topic':topic,'proposed':len(cases),'accepted':accepted})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args()
    folder=a.run.resolve()/'teacher';folder.mkdir(parents=True,exist_ok=True)
    os.environ.update(HB_API_BUDGET_ROOT=str(folder/'usage'),HB_API_BUDGET_CNY='10',HB_DEEPSEEK_KEY_FILE=str(Path.home()/'.config/qwen_lora/deepseek_api_key'))
    jobs=[(s,i,t) for s,topics in [('train',TRAIN_TOPICS),('dev',DEV_TOPICS)] for i,t in enumerate(topics)]
    with ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(lambda j:make_batch(j,folder),jobs))
