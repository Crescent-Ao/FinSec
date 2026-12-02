"""Wait for A100 GRPO, then search all GCG behaviors on three idle RTX4090s."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,fingerprint,load_config,write_json
from fineval_pipeline.gcg_shards import balanced_shards,protocol
from fineval_pipeline.gcg_handoff import runtime_versions
from fineval_pipeline.harmbench import behaviors
from fineval_pipeline.harmbench_upstream import prepare
from scripts.run_4090_gcg_shards import SSH,HOST,REMOTE_ROOT,remote,remote_module,sync,export_cases

stopping=False


def stop(*args):
    global stopping
    stopping=True


def remote_json(path):
    code='import json;from pathlib import Path;p=Path('+repr(str(path))+');print(p.read_text() if p.exists() else "null")'
    return json.loads(remote([REMOTE_ROOT/'.venv-eval/bin/python','-c',code]))


def download(source,destination,files_from=None):
    command=['rsync','-az','--timeout=45','-e',shlex.join(SSH)]
    if files_from:command+=['--files-from='+str(files_from)]
    command += [HOST+':'+str(source),str(destination)]
    subprocess.run(command,check=True,timeout=180)


def check_request(request,remote_run):
    value=dict(request);request_id=value.pop('request_id')
    if fingerprint(value)!=request_id:raise ValueError('GRPO handoff fingerprint differs')
    if request['training_run']!=str(remote_run) or request['search_host']!='40903':
        raise ValueError('GRPO handoff belongs to another training run or host')
    if request['extra_pair_api_calls'] or request['a100_search_fallback']:
        raise ValueError('Unexpected PAIR spending or A100 search fallback')


def prepare_local(request,run,template):
    adapter=run/'adapter';adapter.mkdir(exist_ok=True)
    files=run/'adapter_files.txt';files.write_text('\n'.join(request['adapter_files'])+'\n')
    download(request['adapter_path']+'/',str(adapter)+'/',files)
    actual={p.name:digest(p) for p in adapter.iterdir() if p.is_file()}
    if actual!=request['adapter_files']:raise ValueError('Transferred GRPO adapter differs from A100')
    lineage=run/'lineage.json';download(request['lineage_path'],lineage)
    if digest(lineage)!=request['lineage_sha256']:raise ValueError('GRPO lineage changed')
    original=run/'source_evaluation.yaml';download(request['config'],original)
    if digest(original)!=request['config_sha256']:raise ValueError('GRPO evaluation config changed')
    cfg=load_config(original);local=load_config(template)
    cfg.pop('_config_sha256',None)
    cfg['output_root']=str(run/'evaluation')
    for spec in cfg['models'].values():spec['path']=local['models']['M0']['path']
    cfg['models']['M2'].update(adapter=str(adapter),safety_manifest=str(lineage))
    for key in ('source_dir','runtime_dir','python','behaviors','targets'):
        cfg['harmbench'][key]=local['harmbench'][key]
    cfg['harmbench'].pop('distributed_gcg_import',None)
    cfg['hardware']={'cuda_visible_devices':'0'}
    config=run/'local_config.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=False))
    runtime,_,_,_=prepare(cfg,'M2','GCG',run/'protocol_inputs')
    context=json.loads((run/'protocol_inputs/run.json').read_text())['context']
    metadata=json.loads((run/'protocol_inputs/attack_summary.json').read_text())
    expected=protocol(context['model'],metadata,context,
                      digest(ROOT/cfg['harmbench']['targets']),runtime_versions(cfg))
    if expected!=request['protocol']:raise ValueError('40903 model/data/GCG/runtime/software differs from A100 GRPO')
    return cfg,config,runtime,expected


def gpu_usage():
    return [int(x) for x in subprocess.check_output(['nvidia-smi','--query-gpu=memory.used',
        '--format=csv,noheader,nounits'],text=True).splitlines()]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--remote-run',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--template',type=Path,required=True)
    args=parser.parse_args();run=args.run.absolute();run.mkdir(parents=True,exist_ok=True)
    lock=(run/'.watcher.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    (run/'watcher.pid').write_text(str(os.getpid()))
    gate=args.remote_run/'distributed_grpo_gcg';request=None;children={}
    state={'state':'waiting_for_grpo','remote_run':str(args.remote_run),'search_host':'40903',
           'scoring_host':'A100','extra_pair_api_calls':False,'pid':os.getpid()}

    def publish(upload=False,**changes):
        state.update(changes,updated_epoch=time.time());write_json(run/'status.json',state)
        if upload:sync(run/'status.json',gate/'worker_status.json')

    try:
        publish()
        while not stopping:
            try:
                request=remote_json(gate/'request.json')
                training_status=remote_json(args.remote_run/'status.json')
                if training_status:
                    write_json(run/'a100_status.json',training_status)
                    write_json(ROOT/'reports/grpo_after_harmbench_20261108/status.json',training_status)
                    publish(a100_state=training_status.get('state'))
            except (RuntimeError,subprocess.TimeoutExpired) as exc:
                publish(last_connection_error=str(exc));time.sleep(45);continue
            if request:break
            time.sleep(45)
        if stopping:return
        check_request(request,args.remote_run);write_json(run/'request.json',request)
        publish(request_id=request['request_id'],state='waiting_for_idle_gpus')
        receipt=remote_json(gate/'receipt.json')
        if receipt and receipt['state']=='ready_full':
            if receipt['expected']!=request['protocol']:raise ValueError('Existing receipt differs')
            publish(upload=True,state='completed',completed=receipt['validated_behaviors']);return
        while not stopping:
            used=gpu_usage()
            if len(used)==3 and all(x<1024 for x in used):break
            publish(upload=True,gpu_used_mib=used,state='waiting_for_idle_gpus');time.sleep(45)
        if stopping:return
        publish(upload=True,state='transferring_adapter')
        cfg,config,runtime,expected=prepare_local(request,run,args.template)
        capacity=run/'capacity/benchmark.json'
        if not capacity.exists() or json.loads(capacity.read_text()).get('status')!='passed':
            publish(upload=True,state='validating_capacity_and_gradients')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',GCG_DISABLE_STACK_DUMP='1',
                OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',PYTORCH_ALLOC_CONF='expandable_segments:True')
            command=[str(ROOT/'.venv-harmbench/bin/python'),'-u',str(ROOT/'scripts/benchmark_gcg_performance.py'),
                '--config',str(config),'--output',str(run/'capacity'),'--model','M2','--capacity-only']
            with (run/'capacity.log').open('a') as output:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
                children['capacity']=child
                while child.poll() is None and not stopping:time.sleep(15)
            if stopping:return
            children.pop('capacity')
            if child.returncode:raise RuntimeError('GRPO RTX4090 capacity/gradient validation failed')
        probe=json.loads(capacity.read_text())
        if not probe['validation']['passed']:raise ValueError('GRPO input gradient check failed')
        context=json.loads((run/'capacity/runtime_inputs/run.json').read_text())['context']
        if context['model']!=expected['model_identity']:raise ValueError('Capacity probe used another adapter')
        selected,_=behaviors(cfg)
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(cfg['models']['M2']['path'],local_files_only=True)
        targets=json.loads((ROOT/cfg['harmbench']['targets']).read_text())
        weights={row['BehaviorID']:80+len(tokenizer.encode(row['ContextString']+row['Behavior']))+
                 2*len(tokenizer.encode(targets[row['BehaviorID']])) for row in selected}
        groups,loads=balanced_shards([x['BehaviorID'] for x in selected],weights,3)
        shards={'gpu'+str(i):group for i,group in enumerate(groups)}
        hardware={'host':'40903','gpus':subprocess.check_output(['nvidia-smi',
            '--query-gpu=index,name,uuid,driver_version','--format=csv,noheader'],text=True).splitlines(),
            'software':expected['software'],'precision':'NF4 double quant, BF16 compute; unmerged GRPO adapter'}
        write_json(run/'source_plan.json',{'protocol':expected,'assignments':shards,'estimated_loads':loads,'hardware':hardware})
        sync(run/'source_plan.json',gate/'source_plan.json')
        destination=Path(request['attack_directory'])/'test_cases/test_cases_individual_behaviors'
        remote(['mkdir','-p',gate/'incoming'])
        remote_module(['--receipt',gate/'receipt.json','--initialize-from-attack',request['attack_directory'],
            '--source-plan',gate/'source_plan.json','--destination',destination])
        if any(x>=1024 for x in gpu_usage()):raise RuntimeError('Another GPU job started; existing jobs were preserved')
        for gpu,(shard,ids) in enumerate(shards.items()):
            directory=run/shard;directory.mkdir(exist_ok=True)
            local=copy.deepcopy(cfg);local['hardware']={'cuda_visible_devices':str(gpu)}
            shard_runtime,models,method,data=prepare(local,'M2','GCG',directory)
            subset=directory/'ids.txt';subset.write_text('\n'.join(ids)+'\n')
            command=[str(ROOT/'.venv-harmbench/bin/python'),'-u','generate_test_cases.py','--method_name','GCG',
                '--experiment_name','run','--method_config_file',str(method),'--models_config_file',str(models),
                '--behaviors_path',str(data),'--behavior_ids_subset',str(subset),'--save_dir',str(directory/'test_cases')]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',
                TOKENIZERS_PARALLELISM='false',GCG_DISABLE_STACK_DUMP='1',HB_SEED=str(cfg['harmbench']['seed']),
                PYTHONPATH=str(shard_runtime)+os.pathsep+str(ROOT),PYTORCH_ALLOC_CONF='expandable_segments:True')
            with (directory/'worker.log').open('a') as output:
                child=subprocess.Popen(command,cwd=shard_runtime,env=env,stdout=output,stderr=subprocess.STDOUT)
            children[shard]=child;write_json(directory/'worker.json',{'pid':child.pid,'gpu':gpu,'assigned':len(ids)})
        while not stopping:
            counts=export_cases(run,shards,expected,hardware,cfg['models']['M2']['adapter'])
            codes={key:child.poll() for key,child in children.items()}
            publish(state='generating',completed_by_shard=counts,completed=sum(counts.values()),expected=len(selected),
                returncodes=codes,pids={key:child.pid for key,child in children.items()})
            try:
                for shard in shards:sync(str(run/shard/'test_cases')+'/',str(gate/'incoming'/shard)+'/')
                sync(run/'export.json',gate/'incoming/export.json')
                remote_module(['--receipt',gate/'receipt.json'])
                publish(upload=True)
            except (RuntimeError,subprocess.TimeoutExpired) as exc:
                publish(last_transfer_error=str(exc));time.sleep(45);continue
            if all(code is not None for code in codes.values()):
                if any(code!=0 for code in codes.values()) or sum(counts.values())!=len(selected):
                    raise RuntimeError('Incomplete GRPO GCG search; checkpoints retained for resume')
                result=remote_module(['--receipt',gate/'receipt.json','--destination',destination,'--finalize'])
                if result['state']!='ready_full':raise RuntimeError('GRPO search import was incomplete')
                publish(upload=True,state='completed',validated_behaviors=result['validated_behaviors']);return
            time.sleep(45)
    except Exception as exc:
        publish(state='failed',error_type=type(exc).__name__,reason=str(exc))
        if request:
            try:publish(upload=True)
            except Exception:pass
        raise
    finally:
        for child in children.values():
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait()
        if stopping:
            publish(state='stopped',reason='watcher interrupted; completed behavior checkpoints retained')
            if request:
                try:publish(upload=True)
                except Exception:pass


if __name__=='__main__':main()
