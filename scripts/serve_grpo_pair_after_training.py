"""Serve the final GRPO NF4 target under the A100 project lease."""
import fcntl
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,write_json
from fineval_pipeline.gpu_lease import acquire_a100_lease

HARD=ROOT/'outputs/security_hardening_20261109_v1'
TRAIN=HARD/'grpo_resumed_from_dpo'
RUN=HARD/'grpo_PAIR_target'


def main():
    RUN.mkdir(exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def publish(state,**extra):write_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),'API_calls':0,**extra})
    while True:
        state=json.loads((TRAIN/'status.json').read_text())
        if state['state']=='completed_training_and_FinEval':break
        if state['state']=='failed':raise RuntimeError('GRPO training or FinEval failed; inspect before PAIR')
        publish('waiting_for_final_GRPO_and_FinEval',training_state=state['state']);time.sleep(20)
    completed=json.loads((TRAIN/'training_completed.json').read_text());checkpoint=Path(completed['checkpoint'])
    if digest(checkpoint/'adapter_model.safetensors')!=completed['adapter_sha256']:
        raise ValueError('Final GRPO weights changed')
    cfg=yaml.safe_load((TRAIN/'evaluation.yaml').read_text())
    cfg['harmbench'].pop('distributed_gcg_import',None)
    cfg['harmbench']['api_runtime_dir']=str(RUN/'runtime/HarmBench_PAIR')
    cfg['harmbench']['pair'].update(provider='deepseek',model='deepseek-flash',budget_cny=None,
        n_streams=3,steps=3,max_retries=2,attack_max_n_tokens=512,judge_max_n_tokens=64)
    (RUN/'evaluation.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    token=RUN/'rpc_token'
    fd=os.open(token,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as out:out.write(secrets.token_hex(32))
    publish('waiting_for_A100_GRPO_PAIR_lease')
    lease=acquire_a100_lease('final GRPO PAIR target, after training',RUN/'gpu_lease.json');child=None
    try:
        while True:
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if free>=18*1024:break
            publish('waiting_for_external_GPU_memory',free_MiB=free,required_MiB=18*1024);time.sleep(20)
        with (RUN/'target.log').open('a') as out:
            child=subprocess.Popen([str(ROOT/'.venv-harmbench/bin/python'),'-u',str(ROOT/'scripts/serve_pair_target.py'),
                '--config',str(RUN/'evaluation.yaml'),'--variant','grpo','--port','18930','--token-file',str(token),
                '--run',str(RUN/'target')],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false'))
            publish('loading_GRPO_PAIR_target',child_pid=child.pid)
            while not (RUN/'target/health.json').exists():
                if child.poll() is not None:raise RuntimeError('GRPO target failed during model loading')
                time.sleep(5)
            publish('serving',child_pid=child.pid,checkpoint=str(checkpoint),port=18930)
            while child.poll() is None:
                if (RUN/'stop_requested').exists():child.terminate()
                time.sleep(3)
            if child.returncode not in (0,-15):raise RuntimeError('GRPO PAIR target failed')
            publish('completed',checkpoint=str(checkpoint))
    finally:
        if child and child.poll() is None:
            child.terminate();child.wait(timeout=20)
        lease.close()


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','pid':os.getpid(),'reason':str(error),'API_calls':0})
        raise
