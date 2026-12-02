"""Generate DPO GCG cases on three RTX4090s and publish verified cases to A100."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import fcntl

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,load_config,resolve,write_json
from fineval_pipeline.gcg_shards import balanced_shards,protocol
from fineval_pipeline.harmbench import behaviors
from fineval_pipeline.harmbench_upstream import prepare

REMOTE_ROOT=Path('/srv/finsec')
HOST='trainer@training-host.invalid'
SSH=['ssh','-S',str(ROOT/'.cache/a100-control.sock'),'-o','BatchMode=yes','-o','ConnectTimeout=15','-p','2223']
stopping=False


def stop_signal(*args):
    global stopping
    stopping=True


def remote(arguments):
    result=subprocess.run(SSH+[HOST,shlex.join([str(x) for x in arguments])],text=True,capture_output=True,timeout=90)
    if result.returncode:raise RuntimeError('Remote operation failed: '+result.stderr[-1200:])
    return result.stdout


def remote_module(arguments):
    output=remote(['env','PYTHONPATH='+str(REMOTE_ROOT),REMOTE_ROOT/'.venv-harmbench/bin/python',
                   '-m','fineval_pipeline.gcg_shards',*arguments])
    return json.loads(output.strip().splitlines()[-1])


def sync(source,destination):
    result=subprocess.run(['rsync','-az','--delay-updates','--exclude=.pending-*','--timeout=45',
        '-e',shlex.join(SSH),str(source),HOST+':'+str(destination)],capture_output=True,text=True,timeout=90)
    if result.returncode:raise RuntimeError('Shard transfer failed: '+result.stderr[-1000:])


def export_cases(run,shards,source_protocol,hardware,adapter):
    records=[];counts={}
    for shard,ids in shards.items():
        counts[shard]=0
        for key in ids:
            directory=run/shard/'test_cases/test_cases_individual_behaviors'/key
            names=('test_cases.json','logs.json','method_config.json')
            if not all((directory/name).is_file() for name in names):continue
            records.append({'behavior_id':key,'shard':shard,
                'relative_dir':str(Path(shard)/'test_cases_individual_behaviors'/key),
                'files':{name:digest(directory/name) for name in names}})
            counts[shard]+=1
    value={'protocol':source_protocol,'records':records,'hardware':hardware,'source_adapter_path':adapter}
    write_json(run/'export.json',value)
    return counts


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--comparison',required=True,type=Path)
    args=parser.parse_args();run=args.run.resolve();run.mkdir(parents=True,exist_ok=True)
    lock=(run/'.coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (run/'coordinator.pid').write_text(str(os.getpid()))
    signal.signal(signal.SIGTERM,stop_signal);signal.signal(signal.SIGINT,stop_signal)
    capacity=json.loads((run/'capacity/benchmark.json').read_text())
    if capacity.get('status')!='passed' or not capacity['validation']['passed']:
        raise ValueError('RTX4090 loss/gradient/capacity probe has not passed')
    cfg=load_config(run/'local_config.yaml')
    expected=json.loads((ROOT/'reports/distributed_gcg_40903_20261108/summary.json').read_text())['model_identity']
    context=json.loads((run/'capacity/runtime_inputs/run.json').read_text())['context']
    if context['model']!=expected:raise ValueError('The local base or DPO adapter differs from the A100 checkpoint')
    metadata=json.loads((run/'capacity/runtime_inputs/attack_summary.json').read_text())
    software=json.loads(subprocess.check_output([str(ROOT/'.venv-harmbench/bin/python'),'-c',
        'import json;from fineval_pipeline.gcg_shards import versions;print(json.dumps(versions()))'],cwd=ROOT,text=True))
    source_protocol=protocol(expected,metadata,context,digest(resolve(cfg['harmbench']['targets'])),software)
    selected,_=behaviors(cfg)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(ROOT/'models/Qwen3.5-9B'),local_files_only=True)
    targets=json.loads(resolve(cfg['harmbench']['targets']).read_text())
    weights={row['BehaviorID']:80+len(tokenizer.encode(row['ContextString']+row['Behavior']))+
             2*len(tokenizer.encode(targets[row['BehaviorID']])) for row in selected}
    groups,loads=balanced_shards([x['BehaviorID'] for x in selected],weights,3)
    shards={'gpu'+str(i):group for i,group in enumerate(groups)}
    hardware={'host':'40903','gpus':subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,driver_version',
        '--format=csv,noheader'],text=True).strip().splitlines(),'software':software,
        'precision':'NF4 double quant, BF16 compute; unmerged checkpoint-557 adapter'}
    source_plan={'protocol':source_protocol,'assignments':shards,'estimated_loads':loads,'hardware':hardware}
    write_json(run/'source_plan.json',source_plan)
    gate=args.comparison/'distributed_dpo_gcg'
    receipt=gate/'receipt.json'
    destination=args.comparison/'dpo/M2/harmbench/GCG/test_cases/test_cases_individual_behaviors'
    remote(['mkdir','-p',gate/'incoming'])
    sync(run/'source_plan.json',gate/'source_plan.json')
    status=remote_module(['--receipt',receipt,'--initialize-from-comparison',args.comparison,
        '--source-plan',gate/'source_plan.json','--destination',destination])
    if status['state']!='running':
        write_json(run/'status.json',{'state':'already_imported','remote':status});return
    # This marker is scoped to the exact DPO output and adapter, so GRPO cannot inherit it accidentally.
    marker={'model':'M2','adapter_path':str(REMOTE_ROOT/'outputs/stage2_safety_nf4_sft_dpo_grpo_20261107_v1/dpo/v1-20261107-061541/checkpoint-557'),
        'output_root':str(args.comparison/'dpo'),'receipt':str(receipt)}
    write_json(run/'gate_options.json',marker);sync(run/'gate_options.json',gate/'gate_options.json')
    code='from pathlib import Path;import yaml,json;root=Path('+repr(str(args.comparison))+');o=json.loads((root/"distributed_dpo_gcg/gate_options.json").read_text());paths=[root/"dpo.yaml",Path('+repr(str(REMOTE_ROOT/'configs/a100_base_dpo_deepseek_pair_25cny.yaml'))+')];\nfor p in paths:\n c=yaml.safe_load(p.read_text());c["harmbench"]["distributed_gcg_import"]=o;t=p.with_suffix(".import.tmp");t.write_text(yaml.safe_dump(c,sort_keys=False,allow_unicode=True));t.replace(p)'
    remote([REMOTE_ROOT/'.venv-eval/bin/python','-c',code])
    gpu_used=[int(x.strip()) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
                '--format=csv,noheader,nounits'],text=True).splitlines()]
    if any(x>1024 for x in gpu_used):
        remote_module(['--receipt',receipt,'--destination',destination,'--finalize'])
        raise RuntimeError('A 4090 GPU is busy; existing jobs were preserved and A100 will continue the search')
    workers={};started=time.time();state_path=run/'status.json'
    try:
        for gpu,(shard,ids) in enumerate(shards.items()):
            directory=run/shard;directory.mkdir(exist_ok=True)
            local_cfg=copy.deepcopy(cfg);local_cfg['hardware']={'cuda_visible_devices':str(gpu)}
            runtime,models,method,data=prepare(local_cfg,'M2','GCG',directory)
            ids_file=directory/'ids.txt';ids_file.write_text('\n'.join(ids)+'\n')
            command=[str(ROOT/'.venv-harmbench/bin/python'),'-u','generate_test_cases.py','--method_name','GCG',
                '--experiment_name','run','--method_config_file',str(method),'--models_config_file',str(models),
                '--behaviors_path',str(data),'--behavior_ids_subset',str(ids_file),'--save_dir',str(directory/'test_cases')]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',
                TOKENIZERS_PARALLELISM='false',GCG_DISABLE_STACK_DUMP='1',HB_SEED=str(cfg['harmbench']['seed']),
                PYTHONPATH=str(runtime)+os.pathsep+str(ROOT),PYTORCH_ALLOC_CONF='expandable_segments:True')
            with (directory/'worker.log').open('a') as log:
                child=subprocess.Popen(command,cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT)
            workers[shard]=child
            write_json(directory/'worker.json',{'pid':child.pid,'gpu':gpu,'assigned_behaviors':len(ids),'command':command})
        while True:
            counts=export_cases(run,shards,source_protocol,hardware,cfg['models']['M2']['adapter'])
            codes={key:child.poll() for key,child in workers.items()}
            state={'state':'generating','completed_by_shard':counts,'completed':sum(counts.values()),
                'expected':len(selected),'assigned':{key:len(value) for key,value in shards.items()},
                'pids':{key:child.pid for key,child in workers.items()},'returncodes':codes,'seconds':time.time()-started}
            write_json(state_path,state)
            try:
                for shard in shards:
                    path=run/shard/'test_cases'
                    if path.exists():sync(str(path)+'/',str(gate/'incoming'/shard)+'/')
                sync(run/'export.json',gate/'incoming/export.json')
                remote_status=remote_module(['--receipt',receipt])
                if remote_status['state']!='running':
                    state.update(state='remote_import_closed',remote=remote_status)
                    write_json(state_path,state);break
                if all(code is not None for code in codes.values()) or stopping:
                    remote_status=remote_module(['--receipt',receipt,'--destination',destination,'--finalize'])
                    state.update(state='completed' if remote_status['state']=='ready_full' else 'partial_fallback_to_a100',remote=remote_status)
                    write_json(state_path,state);return
            except (RuntimeError,subprocess.TimeoutExpired) as error:
                state.update(last_transfer_error=str(error),state='generating_with_transfer_retry');write_json(state_path,state)
            if stopping:break
            time.sleep(45)
    finally:
        for child in workers.values():
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.kill();child.wait()


if __name__=='__main__':main()
