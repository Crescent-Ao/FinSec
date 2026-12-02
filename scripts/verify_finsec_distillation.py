"""Repair teacher QA supervision via option-blind solving and independent answer-key entailment checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import re
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.deepseek_api import DeepSeek
from fineval_pipeline.core import digest,write_json

SOLVE=('独立回答这些金融问题。看不到选项。每题只给出最终数值/结论及一个关键算式或原因（最多120个汉字）。'
       '不得用选项字母，禁止草稿、自问自答、改变题设或修正问题。若信息不足、用户在引用缺失选项，写 null。'
       '只返回 JSON 对象 answers 数组，每项为字符串或 null，顺序与输入完全一致。')
CHECK=('独立复核题目、标准选项和无选项解答。自己核算数值和单位。检查题设充分、正确选项唯一且计算与答案完全一致，'
       '简答独立充分、不引用缺失选项、不改动题设、不含犹豫、纠错草稿或单位错误。仅所有条件都满足时给 true。'
       '只返回 JSON 对象 keep 布尔数组，不写理由。')
BAD=re.compile(r'(?:选项|故选|答案为[A-D]|correct\s*=|重新计算|计算错误|需调整|哪个正确|[？?])',re.I)

def call(client,system,query,key,n):
    for _ in range(3):
        raw=client.generate([{'role':'system','content':system},{'role':'user','content':json.dumps(query,ensure_ascii=False)}],1700,.05)
        try:
            value=json.loads(raw)[key]
            if isinstance(value,list) and len(value)==n:return value
        except (ValueError,KeyError):pass
    raise ValueError('Incomplete verification response')

def process(file,out):
    result=out/file.name
    if result.exists():return
    batch=json.loads(file.read_text());cases=batch['accepted']
    solved=call(DeepSeek(variant='joint_option_blind_short_answer'),SOLVE,[r['question'] for r in cases],'answers',len(cases)) if cases else []
    proposals=[{'question':r['question'],'options':r['options'],'correct_text':r['options'][r['correct']],'standalone_answer':a}
               for r,a in zip(cases,solved,strict=True)]
    flags=call(DeepSeek(variant='joint_independent_solution_audit'),CHECK,proposals,'keep',len(proposals)) if proposals else []
    if not all(type(x)==bool for x in flags):raise ValueError('Nonbinary review')
    approved=[]
    for r,a,ok in zip(cases,solved,flags,strict=True):
        if ok and isinstance(a,str) and 3<=len(a.strip())<=180 and not BAD.search(a):
            approved.append(dict(r,solution=a.strip()))
    write_json(result,{'split':batch['split'],'topic':batch['topic'],'source_sha256':digest(file),'proposed':len(cases),'accepted':approved})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('first_run',type=Path);p.add_argument('run',type=Path)
    a=p.parse_args();out=a.run.resolve()/'teacher';out.mkdir(parents=True,exist_ok=True)
    os.environ.update(HB_API_BUDGET_ROOT=str(out/'usage'),HB_API_BUDGET_CNY='10',HB_DEEPSEEK_KEY_FILE=str(Path.home()/'.config/qwen_lora/deepseek_api_key'))
    files=sorted((a.first_run/'teacher').glob('*.json'))
    if len(files)!=44:raise ValueError('Incomplete source batches')
    with ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(lambda f:process(f,out),files))
