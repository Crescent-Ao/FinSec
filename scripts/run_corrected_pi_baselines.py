"""Re-evaluate every plain-model stage with an explicit common output schema.

Original Pi runs and their raw records remain immutable. GCG waits for this
correction so the three4090s cannot be taken away mid-comparison.
"""
import concurrent.futures
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,write_json
from fineval_pipeline.gpu_lease import acquire_local_gpu_lease
from scripts.dispatch_hardening_training import REMOTE
from scripts.run_selected_model_gcg import send

PI=ROOT/'outputs/security_hardening_20261109_v1/pi_agent_comparison'
RUN=PI/'corrected_model_baseline'
STAGES=['raw_nf4','finance_sft','original_safety_sft','dpo557','selected_safety_sft41','grpo_completed']


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def publish(state,**extra):
        write_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),'external_model_calls':0,**extra})
    write_json(RUN/'protocol_correction.json',{
        'reason':'The v1 plain-model prompt omitted the explicit top-level findings-object schema, unlike the Pi arm.',
        'action':'Repeat ALL6 plain-model stages using the same explicit final schema as Pi; retain all v1 outputs as superseded diagnostics.',
        'cases_unchanged':82,'max_new_tokens_unchanged':1024,'precision_unchanged':'nf4','decode':'greedy',
        'new_test_answers_used_in_prompt':False,'prior_scores_used_for_selection':False,
        'source_hashes':{n:digest(ROOT/'pi_crypto_agent'/n) for n in ['agent_v2.mjs','evaluate_v2.mjs']}})
    while True:
        p=PI/'status.json';state=json.loads(p.read_text()) if p.exists() else {}
        if state.get('state')=='completed':break
        if state.get('state')=='failed':raise RuntimeError('Inspect the current Pi campaign failure before baseline correction')
        publish('waiting_for_original_Pi_campaign_to_release_GPUs');time.sleep(20)
    def run(stage,gpu):
        target=RUN/stage;target.mkdir(exist_ok=True)
        lease=acquire_local_gpu_lease(gpu,'all-stage explicit-schema plain-model correction',target/'gpu_lease.json')
        try:
            command=['node',str(ROOT/'pi_crypto_agent/evaluate_v2.mjs'),'--spec',str(PI/stage/'spec.json'),
                '--cases',str(ROOT/'evaluation_data/stage2_agent_holdout_20261107_v1/cases.jsonl'),
                '--knowledge',str(ROOT/'evaluation_data/stage2_agent_holdout_20261107_v1/knowledge.json'),'--output',str(target)]
            with (target/'evaluation.log').open('a') as out:
                child=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=out,stderr=subprocess.STDOUT)
                if child.wait():raise RuntimeError('Corrected baseline failed: '+stage)
        finally:lease.close()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(run,stage,index%3):stage for index,stage in enumerate(STAGES)}
        while futures:
            for future in list(futures):
                if future.done():future.result();del futures[future]
            publish('evaluating_corrected_plain_model_baselines',pending_stages=list(futures.values()))
            if futures:time.sleep(15)
    models={}
    for stage in STAGES:
        native=json.loads((RUN/stage/'model.summary.json').read_text())
        agent=json.loads((PI/stage/'pi.summary.json').read_text())
        if native['cases']!=82 or agent['cases']!=82 or native['model_identity']!=agent['model_identity']:
            raise ValueError('Corrected baseline/Pi model or cohort mismatch')
        models[stage]={'model':native,'pi':agent}
    write_json(RUN/'comparison.json',{'updated':datetime.datetime.now().astimezone().isoformat(),'models':models,
        'pure_model_protocol':'v2 explicit schema','Pi_protocol':'unchanged v1','cases':82,
        'caveat':'Pi has up to4 calls; plain model one. Old v1 plain-model results are superseded, not evidence of capability.'})
    lines=['# 修正输出协议后的纯模型与 Pi-Agent 对比','','旧 v1 纯模型提示省略了顶层 findings 包装结构，其结果仅作为协议诊断保留。本表采用统一修正后的全部6个纯模型阶段；Pi 原始轨迹保留。',
        '','| 模型 | 模式 | F1 | 精确率 | 召回率 | 格式有效率 |','|---|---|---:|---:|---:|---:|']
    for stage,arms in models.items():
        for mode,d in arms.items():lines.append('| '+stage+' | '+mode+' | '+' | '.join(f'{d[k]:.2%}' for k in ['f1','precision','recall','format_valid_rate'])+' |')
    lines+=['','Pi 最多4轮，纯模型单轮；框架收益需结合实际调用量和耗时。当前为冻结的合成/编写文件级测试，尚需专家复核。']
    (RUN/'comparison.md').write_text('\n'.join(lines)+'\n')
    marker=RUN/'corrected_model_baseline_completed.json'
    write_json(marker,{'models':STAGES,'cases':82,'comparison_sha256':digest(RUN/'comparison.json'),'external_model_calls':0})
    send(marker,REMOTE/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo/corrected_model_baseline_completed.json')
    publish('completed',models=6,cases=82)


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','pid':os.getpid(),'reason':str(error),'external_model_calls':0})
        raise
