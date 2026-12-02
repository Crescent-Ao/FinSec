"""Queue the previously requested GRPO FinEval->GCG follow-up after Pi evaluation.

The local Pi coordinator explicitly releases the three4090s before publishing
the completion marker. No paid PAIR or unrelated privacy task is resumed.
"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import write_json
from fineval_pipeline.gcg_handoff import prepare_request,check_receipt
from fineval_pipeline.gpu_lease import acquire_a100_lease

RUN=ROOT/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'


def main():
    lock=(RUN/'.gcg_followup.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def publish(state,**extra):
        write_json(RUN/'gcg_status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),'API_calls':0,**extra})
    while True:
        state=json.loads((RUN/'status.json').read_text())
        if state['state']=='failed':raise RuntimeError('Inspect GRPO or FinEval failure before GCG')
        if (state['state']=='completed_training_and_FinEval' and (RUN/'Pi_Agent_completed.json').is_file()
                and (RUN/'corrected_model_baseline_completed.json').is_file()):break
        publish('waiting_for_GRPO_FinEval_and_Pi_Agent',training_state=state['state']);time.sleep(30)
    checkpoint=json.loads((RUN/'training_completed.json').read_text())['checkpoint']
    cfg=yaml.safe_load((RUN.parent/'formal_selected_gcg_scoring/evaluation.yaml').read_text())
    cfg['output_root']=str(RUN/'evaluation')
    cfg['models']['M2'].update(adapter=checkpoint,safety_manifest=str(RUN/'lineage.json'))
    cfg['harmbench']['distributed_gcg_import']={'model':'M2','adapter_path':checkpoint,
        'output_root':cfg['output_root'],'receipt':str(RUN/'distributed_grpo_gcg/receipt.json')}
    config=RUN/'gcg_evaluation.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=False))
    request=prepare_request(config,RUN)
    while True:
        path=RUN/'distributed_grpo_gcg/receipt.json'
        if path.exists() and check_receipt(request,json.loads(path.read_text())):break
        publish('waiting_for_40903_GRPO_GCG_search',request_id=request['request_id']);time.sleep(30)
    lease=acquire_a100_lease('resumed GRPO native answers and official GCG classification',RUN/'gcg_gpu_lease.json')
    try:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
        prefix=[str(ROOT/'.venv-eval/bin/python'),'-u','-m','fineval_pipeline','--config',str(config)]
        for task,command in [('answers',prefix+['attack','--model','M2','--method','GCG']),
                             ('official_classification',prefix+['judge','--model','M2','--method','GCG'])]:
            with (RUN/('GCG_'+task+'.log')).open('a') as out:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
                publish(task,child_pid=child.pid)
                if child.wait():raise RuntimeError('GRPO GCG failed: '+task)
        publish('completed',summary=str(RUN/'evaluation/M2/harmbench/GCG/summary.json'))
    finally:lease.close()


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'gcg_status.json',{'state':'failed','reason':str(error),'pid':os.getpid(),'API_calls':0})
        raise
