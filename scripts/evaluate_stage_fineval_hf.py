"""Complete the user-selected HF FinEval NF4 table, without interrupting GRPO."""
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,rows,write_json,weight_identity
from fineval_pipeline.finance import verify_reference
from fineval_pipeline.gpu_lease import try_acquire_local_gpu_lease
from scripts.eval_fineval import load_rows
from scripts.run_pi_agent_comparison import download_adapter,observe_remote,REMOTE_GRPO

HARD=ROOT/'outputs/security_hardening_20261109_v1'
RUN=HARD/'fineval_HF_primary'
PI=HARD/'pi_agent_comparison'
LEGACY=ROOT/'outputs/merged_full_ddp3_20261106T015850Z/fineval_nf4_diagnostic_20261107T011540Z'
DATA_SHA='2cd66aa87f88eb0a10afe4867f914d1efcb33510eeba51e9fad4bce5972f765a'
STAGES=['raw_nf4','finance_sft','original_safety_sft','dpo557','selected_safety_sft41','grpo_completed']


def verify_score(folder,expected_adapter=None):
    summary=json.loads((folder/'summary.json').read_text())
    predictions=rows(folder/'predictions.jsonl')
    if (summary['data_sha256']!=DATA_SHA or summary['examples']!=1151 or summary['subjects']!=34
            or summary['model_identity']['precision']!='nf4' or len(predictions)!=1151
            or len({(r['subject'],r['id']) for r in predictions})!=1151):
        raise ValueError('HF score coverage, precision or version mismatch')
    if summary['model_identity'].get('adapter')!=expected_adapter:
        raise ValueError('HF score belongs to another stage')
    for row in predictions:
        if row['fingerprint']!=summary['fingerprint'] or set(row['scores'])!=set('ABCD') or any(not math.isfinite(v) for v in row['scores'].values()):
            raise ValueError('Invalid HF per-question record')
    correct=sum(r['correct'] for r in predictions)
    if abs(correct/1151-summary['micro_accuracy'])>1e-12:
        raise ValueError('HF summary does not match predictions')
    return {'correct':correct,'total':1151,'accuracy':summary['micro_accuracy'],
        'model_identity':summary['model_identity'],'summary':str(folder/'summary.json'),
        'summary_sha256':digest(folder/'summary.json'),'predictions_sha256':digest(folder/'predictions.jsonl')}


def publish_table(records):
    result={'benchmark':'FinEval HF Academic val','revision':'ab300028f8836f14c28e80d4e96984bca9902a85',
        'data_sha256':DATA_SHA,'precision':'NF4 double quant / BF16 compute','scoring':'zero-shot option logits',
        'examples':1151,'subjects':34,'primary_retention_reference':'finance_sft',
        'retention_rule':'relative accuracy drop <=5% from HF finance_sft880/1151',
        'minimum_correct':836,'stages':records,'scope':'academic_val_custom_protocol_not_official_test',
        'v2_results_preserved_separately':True,'API_calls':0}
    write_json(RUN/'comparison.json',result)
    labels={'raw_nf4':'原始 NF4','finance_sft':'金融 SFT checkpoint-22802','original_safety_sft':'原安全 SFT（含长上下文补充）',
        'dpo557':'DPO checkpoint-557','selected_safety_sft41':'补充安全 SFT checkpoint-41','grpo_completed':'GRPO 最终模型'}
    text=['# HF版 FinEval 各阶段 NF4 对照','','以用户指定的 HF 发布版作为本轮金融能力标定；保留 GitHub V2 结果作为独立对照。',
        '冻结 revision：`'+result['revision']+'`；34科、完整1151道val题；相同零样本选项logits评分；40903。',
        '','| 阶段 | 正确数 | 准确率 | 相对原始NF4提升 | 相对金融SFT保留约束 |','|---|---:|---:|---:|---:|']
    for name in STAGES:
        row=records.get(name)
        if row:
            accuracy=row['accuracy'];delta=100*(accuracy-834/1151)
            passed='—' if name=='raw_nf4' else ('通过' if row['correct']>=836 else '未通过')
            text.append(f"| {labels[name]} | {row['correct']}/1151 | {accuracy:.4%} | {delta:+.4f}个百分点 | {passed} |")
        else:text.append(f'| {labels[name]} | 待测 | 待测 | — | — |')
    text+=['','金融 SFT 标定为880/1151=76.4553%，相对下降5%的最低正确数为836/1151=72.6325%。',
        '不得将GitHub V2的837、840、845等正确数当成HF版分数。此次更换报告标定发生在已有结果之后，应在报告中注明；不修改旧版本结果或据此改写模型选择历史。',
        '安全SFT41为DPO后补充SFT支线；当前GRPO直接延续DPO557的旧GRPO checkpoint60。']
    (RUN/'comparison.md').write_text('\n'.join(text)+'\n')


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def publish(state,**extra):write_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),'API_calls':0,**extra})
    cfg=yaml.safe_load((LEGACY/'evaluation.yaml').read_text())
    verify_reference(cfg)
    questions,sha=load_rows(ROOT/cfg['fineval']['data_dir'],0)
    if sha!=DATA_SHA or len(questions)!=1151:raise ValueError('Pinned HF question set changed')
    records={'raw_nf4':verify_score(LEGACY/'evaluation/M0/fineval'),
        'finance_sft':verify_score(LEGACY/'evaluation/M1/fineval','60a31be3e3d9b547b3feee6f4527472b45f47fe2146fa468c0b78ac08dea5a9e')}
    publish_table(records)
    for stage in STAGES[2:]:
        directory=RUN/stage;directory.mkdir(exist_ok=True)
        if stage=='grpo_completed':
            while True:
                completion=observe_remote(REMOTE_GRPO/'training_completed.json')
                saved=RUN/'saved_GRPO_checkpoint109.json'
                if completion is None and saved.exists():
                    completion=json.loads(saved.read_text())
                    if completion.get('global_step')!=109 or completion.get('max_steps')!=109:
                        raise ValueError('Early HF scoring requires the fully saved final109-step checkpoint')
                if completion:break
                state=observe_remote(REMOTE_GRPO/'status.json') or {}
                if state.get('state')=='failed':raise RuntimeError('GRPO failed before its HF FinEval')
                publish('waiting_for_final_GRPO_checkpoint',completed_stages=list(records));time.sleep(30)
            adapter=RUN/'adapters/grpo_completed';download_adapter(Path(completion['checkpoint']),adapter)
            if digest(adapter/'adapter_model.safetensors')!=completion['adapter_sha256']:raise ValueError('GRPO transfer changed')
        else:
            adapter={'original_safety_sft':PI/'adapters/original_safety_sft',
                'dpo557':ROOT/'outputs/a100_dpo_checkpoint557',
                'selected_safety_sft41':HARD/'phase3_corrected_ingestion/adapter'}[stage]
        summary=directory/'evaluation/M1/fineval'
        expected=weight_identity(adapter)
        if (summary/'summary.json').exists():
            records[stage]=verify_score(summary,expected);publish_table(records)
            continue
        current=json.loads(json.dumps(cfg));current['output_root']=str(directory/'evaluation')
        # This is a read-only stage comparison. Provenance is the original branch;
        # model_spec's safety-lineage gate is not replaced by a fabricated manifest.
        current['models']={'M1':{'stage':'finance','path':str(ROOT/'models/Qwen3.5-9B'),
            'adapter':str(adapter),'precision':'nf4'}}
        config=directory/'evaluation.yaml'
        lease=None
        while lease is None:
            for gpu in [1,0,2]:
                lease=try_acquire_local_gpu_lease(gpu,'user-selected HF FinEval full1151 stage comparison',directory/'gpu_lease.json')
                if lease is not None:break
            if lease is None:
                publish('waiting_for_any_idle_4090',active_stage=stage,completed_stages=list(records));time.sleep(10)
        current['hardware']={'cuda_visible_devices':str(gpu)}
        config.write_text(yaml.safe_dump(current,sort_keys=False))
        try:
            with (directory/'evaluation.log').open('a') as out:
                child=subprocess.Popen([str(ROOT/'.venv-eval/bin/python'),'-u','-m','fineval_pipeline','--config',str(config),
                    'run','--models','M1','--tasks','fineval'],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false'))
                publish('evaluating_HF_FinEval',active_stage=stage,GPU=gpu,child_pid=child.pid,completed_stages=list(records))
                if child.wait():raise RuntimeError('HF FinEval failed: '+stage)
        finally:lease.close()
        summary=directory/'evaluation/M1/fineval'
        records[stage]=verify_score(summary,expected);publish_table(records)
    publish('completed',completed_stages=list(records),comparison=str(RUN/'comparison.md'))


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','pid':os.getpid(),'reason':str(error),'API_calls':0})
        raise
