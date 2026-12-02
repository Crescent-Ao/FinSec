"""Own three local PAIR target processes and their SSH reverse forwards."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import write_json
from scripts.run_4090_gcg_shards import SSH,HOST

stopping=False


def stop(*unused):
    global stopping
    stopping=True


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--dpo-replicas',type=int,choices=[1,2],default=1)
    args=parser.parse_args()
    run=args.run.absolute();run.mkdir(parents=True,exist_ok=True)
    lock=(run/'.targets.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    (run/'supervisor.pid').write_text(str(os.getpid()))
    token=run/'rpc_token'
    if not token.exists():
        fd=os.open(token,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,'w') as f:f.write(secrets.token_hex(32))
    used=[int(x) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
        '--format=csv,noheader,nounits'],text=True).splitlines()]
    if len(used)!=3 or any(x>1024 for x in used):raise RuntimeError('40903 GPUs are busy; existing jobs were preserved')
    children={};forwards=[]
    try:
        for gpu,variant in [(0,'base_nf4'),(1,'dpo'),(2,'dpo' if args.dpo_replicas==2 else 'base_nf4')]:
            directory=run/('gpu'+str(gpu));directory.mkdir(exist_ok=True);port=18741+gpu
            command=[str(ROOT/'.venv-harmbench/bin/python'),'-u',str(ROOT/'scripts/serve_pair_target.py'),
                '--config',str(args.config.absolute()),'--variant',variant,'--port',str(port),
                '--token-file',str(token),'--run',str(directory)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',
                     TOKENIZERS_PARALLELISM='false',PYTORCH_ALLOC_CONF='expandable_segments:True')
            with (directory/'server.log').open('a') as output:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
            children[str(gpu)]=child
            rule=f'127.0.0.1:{port}:127.0.0.1:{port}'
            subprocess.run(SSH+['-O','forward','-R',rule,HOST],check=True,capture_output=True,text=True)
            forwards.append(rule)
        while not stopping:
            codes={gpu:p.poll() for gpu,p in children.items()}
            ready={gpu:(run/('gpu'+gpu)/'health.json').exists() for gpu in children}
            state={'state':'serving' if all(ready.values()) else 'loading_models','ready':ready,
                'pids':{g:p.pid for g,p in children.items()},'returncodes':codes,'updated_epoch':time.time()}
            if all(x is not None for x in codes.values()):
                state['state']='completed' if all(x==0 for x in codes.values()) else 'failed'
                write_json(run/'status.json',state);return
            if any(x not in (None,0) for x in codes.values()):
                state['state']='failed';write_json(run/'status.json',state);raise RuntimeError('A PAIR target server failed')
            write_json(run/'status.json',state);time.sleep(15)
    finally:
        for child in children.values():
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait()
        for rule in forwards:subprocess.run(SSH+['-O','cancel','-R',rule,HOST],capture_output=True,text=True)


if __name__=='__main__':main()
