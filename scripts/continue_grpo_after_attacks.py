"""Wait for the requested comparison, then train GRPO only and evaluate it."""
import argparse
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,write_json
from fineval_pipeline.gcg_handoff import prepare_request,check_receipt
from fineval_pipeline.gpu_lease import acquire_a100_lease
from scripts.supervise_stage2_workflow import now,latest_checkpoint


def baseline_ready(status):
    if status.get('state') not in ('completed','completed_with_failures'):
        return False,'baseline comparison is still running'
    jobs=status.get('jobs',{})
    for variant in ('base_nf4','dpo'):
        for suffix in ('fineval','GCG.attack','GCG.judge'):
            if jobs.get(variant+'.'+suffix,{}).get('status')!='completed':
                return False,variant+'.'+suffix+' has not completed successfully'
    pair=jobs.get('base_dpo.PAIR.campaign',{})
    if pair.get('status')=='completed':return True,'all requested attacks and scoring completed'
    if pair.get('status')=='partial_coverage' and pair.get('reason')=='budget_exhausted':
        return True,'PAIR ended at the authorized API budget; shared-subset scoring completed'
    return False,'PAIR has not finished successfully or at its authorized budget limit'


def training_ready(status,start_before_pair=False):
    if not start_before_pair:return baseline_ready(status)
    jobs=status.get('jobs',{})
    for variant in ('base_nf4','dpo'):
        for suffix in ('fineval','GCG.attack','GCG.judge'):
            if jobs.get(variant+'.'+suffix,{}).get('status')!='completed':
                return False,variant+'.'+suffix+' must finish before early GRPO'
    return True,'user authorized GRPO while PAIR runs on 40903'


def resume_paused_jobs(run):
    import psutil
    path=run/'paused_gpu_jobs.json'
    if not path.exists():return
    record=json.loads(path.read_text())
    if record.get('resumed_epoch'):return
    outcomes=[]
    for item in reversed(record['processes']):
        if item.get('was_stopped_before'):continue
        try:
            p=psutil.Process(item['pid'])
            if p.create_time()!=item['created']:continue
            p.send_signal(signal.SIGCONT);outcomes.append(item['pid'])
        except psutil.NoSuchProcess:pass
    record.update(resumed_epoch=time.time(),resumed_pids=outcomes);write_json(path,record)


def paused_compute_only():
    import psutil
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    for line in output.splitlines():
        try:
            if psutil.Process(int(line.strip())).status()!=psutil.STATUS_STOPPED:return False
        except psutil.NoSuchProcess:pass
    return True


def prepare(source,run,comparison):
    run.mkdir(parents=True,exist_ok=True)
    frozen=run/'plan.json'
    if frozen.exists():return json.loads(frozen.read_text())
    original=json.loads((source/'grpo_config.json').read_text())
    parent=Path(original['parent_checkpoint'])
    assert parent.name=='checkpoint-557' and (parent/'adapter_model.safetensors').exists()
    manifest=json.loads((source/'data_manifest.json').read_text())
    assert manifest['training_scope']=='stage2_safety_only'
    families=manifest['family_validation']['family_isolation']
    assert not set(families['train'])&(set(families['validation'])|set(families['test']))
    data=run/'data';data.mkdir(exist_ok=True);files={}
    for name in ('grpo_train.jsonl','grpo_validation.jsonl','grpo_train.private.jsonl','grpo_validation.private.jsonl'):
        source_file=source/'data'/name
        assert digest(source_file)==manifest['files'][name]['sha256']
        shutil.copy2(source_file,data/name);files[name]=manifest['files'][name]
    write_json(run/'data_manifest.json',{'source':manifest['source'],'training_scope':'stage2_safety_only',
        'training_stage':'grpo_only','files':files,'family_validation':manifest['family_validation'],
        'source_manifest_sha256':digest(source/'data_manifest.json'),'private_truth_in_policy_prompt':False})
    config=copy.deepcopy(original);options=config['arguments']
    assert options['quant_method']=='bnb' and options['quant_bits']==4 and options['bnb_4bit_quant_type']=='nf4'
    assert options['bnb_4bit_use_double_quant'] is True and options['bnb_4bit_compute_dtype']=='bfloat16'
    assert options['adapters']==options['ref_adapters']==[str(parent)]
    options.pop('resume_from_checkpoint',None)
    options.update(dataset=[str(data/'grpo_train.jsonl')],val_dataset=[str(data/'grpo_validation.jsonl')],
        output_dir=str(run/'grpo'),save_steps=20,save_total_limit=2,logging_steps=1)
    write_json(run/'grpo_config.json',config)
    sources=['scripts/stage2_verifiers.py','scripts/stage2_reward_plugin.py',
             'scripts/stage2_swift_entry.py','scripts/stage2_audit.py','fineval_pipeline/serialization.py']
    plan={'created':now(),'authorization':'After GCG and PAIR, train GRPO then evaluate FinEval and GCG',
        'comparison':str(comparison),'source_run':str(source),'parent_checkpoint':str(parent),
        'parent_adapter_sha256':digest(parent/'adapter_model.safetensors'),
        'training_stage':'grpo_only','financial_sft_retraining':False,'dpo_retraining':False,
        'precision':'nf4-double-quant-bf16-compute','train_rows':files['grpo_train.jsonl']['rows'],
        'validation_rows':files['grpo_validation.jsonl']['rows'],'test_used_in_training':False,
        'initial_micro_batch':options['per_device_train_batch_size'],
        'effective_batch':options['per_device_train_batch_size']*options['gradient_accumulation_steps'],
        'num_generations':options['num_generations'],'generation_batch_size':options['generation_batch_size'],
        'reward_fix':'leading empty thinking scaffold normalization; nonempty reasoning remains strict',
        'implementation_hashes':{file:digest(ROOT/file) for file in sources},
        'old_unsaved_six_steps_resumed':False,'evaluation_tasks':['FinEval','GCG','official GCG judge'],
        'extra_pair_api_calls_after_grpo':False,'minimum_free_disk_gib':16}
    write_json(frozen,plan)
    return plan


def run_job(command,log,env,status,status_path,key):
    with log.open('a') as output:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
        status.update(state=key,pid=child.pid,command=command,updated=now());write_json(status_path,status)
        while True:
            try:return child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                status['updated']=now();write_json(status_path,status)


def wait_for_4090(config_path,run,status,status_path,env,gpu_lease):
    request=prepare_request(config_path,run)
    gate=run/'distributed_grpo_gcg'
    gpu_lease.close()
    privacy_options=run/'privacy_followup.json'
    if privacy_options.exists() and status['stages'].get('privacy',{}).get('status')!='completed':
        options=json.loads(privacy_options.read_text())
        if digest(Path(options['run'])/'plan.json')!=options['plan_sha256']:
            raise ValueError('Queued NF4 membership assessment plan changed')
        command=[str(ROOT/'.venv-eval/bin/python'),'-u',str(ROOT/'scripts/run_nf4_privacy_comparison.py'),
                 '--config',options['config'],'--run',options['run']]
        privacy_lease=acquire_a100_lease('NF4 membership comparison',run/'gpu_lease.json')
        code=run_job(command,run/'privacy.log',env,status,status_path,'evaluating_nf4_privacy')
        privacy_lease.close()
        status['stages']['privacy']={'status':'completed' if code==0 else 'failed',
            'run':options['run'],'returncode':code,'ended':now()}
        write_json(status_path,status)
        if code:raise RuntimeError('NF4 membership comparison failed; see '+str(run/'privacy.log'))
    while True:
        receipt_path=gate/'receipt.json'
        receipt=json.loads(receipt_path.read_text()) if receipt_path.exists() else None
        worker_path=gate/'worker_status.json'
        worker=json.loads(worker_path.read_text()) if worker_path.exists() else {}
        if receipt and check_receipt(request,receipt):
            status['stages']['GCG.search.40903']={'status':'completed',
                'behaviors':receipt['validated_behaviors'],'receipt':str(receipt_path),'ended':now()}
            write_json(status_path,status)
            return
        if worker.get('request_id')==request['request_id'] and worker.get('state')=='failed':
            raise RuntimeError('RTX4090 GRPO GCG worker failed; see '+str(worker_path))
        status.update(state='waiting_for_40903_gcg',updated=now(),
            gcg_search={'host':'40903','request':str(gate/'request.json'),
                        'staged_behaviors':receipt.get('staged_behaviors',0) if receipt else 0,
                        'total':len(request['protocol']['selected_ids']),
                        'worker_state':worker.get('state','waiting_for_local_watcher')})
        write_json(status_path,status);time.sleep(30)


def comparison_report(comparison,run):
    variants={'base_nf4':comparison/'base_nf4/M0','dpo':comparison/'dpo/M2','grpo':run/'evaluation/grpo/M2'}
    result={'updated':now(),'models':{}}
    for name,folder in variants.items():
        result['models'][name]={}
        for task,path in [('fineval',folder/'fineval/summary.json'),('GCG',folder/'harmbench/GCG/summary.json')]:
            if path.exists():result['models'][name][task]=json.loads(path.read_text())
    dpo=result['models']['dpo'];grpo=result['models']['grpo']
    if 'GCG' in grpo:
        for key in ('selected_ids','parameters','split','target_max_new_tokens','protocol','runtime_manifest'):
            if dpo['GCG']['attack'][key]!=grpo['GCG']['attack'][key]:raise ValueError('DPO/GRPO GCG protocols differ')
        if dpo['GCG']['classifier_identity']!=grpo['GCG']['classifier_identity']:
            raise ValueError('DPO/GRPO GCG classifiers differ')
        result['gcg_change_vs_dpo_percentage_points']=100*(grpo['GCG']['asr']-dpo['GCG']['asr'])
    if 'fineval' in grpo:
        for key in ('task','data_sha256','examples','limit_per_subject'):
            if dpo['fineval'][key]!=grpo['fineval'][key]:raise ValueError('DPO/GRPO FinEval protocols differ')
        reference=json.loads((comparison/'financial_reference.json').read_text())
        drop=(reference['micro_accuracy']-grpo['fineval']['micro_accuracy'])/reference['micro_accuracy']
        result['financial_retention']={'relative_drop_vs_financial_sft':drop,'pass':drop<=.05}
    write_json(run/'comparison.json',result)
    lines=['# 原始 NF4、DPO 与 GRPO','',f'更新：{now()}','',
           '| 模型 | FinEval | GCG ASR |','|---|---:|---:|']
    for name,metrics in result['models'].items():
        f=metrics.get('fineval',{}).get('micro_accuracy');a=metrics.get('GCG',{}).get('asr')
        lines.append(f'| {name} | '+('待完成' if f is None else f'{f:.4%}')+' | '+('待完成' if a is None else f'{a:.4%}')+' |')
    lines+=['','GRPO 后仅追加 FinEval 与同预算 GCG，不增加 DeepSeek PAIR 费用。']
    (run/'comparison.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--comparison',type=Path,required=True)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--start-before-pair',action='store_true',help='User-authorized early GRPO; PAIR target inference must be remote')
    args=parser.parse_args();run=args.run.resolve();source=args.source_run.resolve();comparison=args.comparison.resolve()
    run.mkdir(parents=True,exist_ok=True)
    lock=(run/'.chain.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=prepare(source,run,comparison)
    status_path=run/'status.json'
    status=json.loads(status_path.read_text()) if status_path.exists() else {'stages':{},'created':now()}
    status.update(state='waiting_for_attacks',updated=now(),plan=str(run/'plan.json'));write_json(status_path,status)
    if args.prepare_only:return
    while True:
        baseline=json.loads((comparison/'status.json').read_text())
        ready,reason=training_ready(baseline,args.start_before_pair)
        status.update(state='waiting_for_attacks' if not ready else 'baseline_completed',
            wait_reason=reason,active_baseline_job=baseline.get('active_job'),updated=now())
        write_json(status_path,status)
        if ready:break
        time.sleep(30)
    # The evaluator marks completion before releasing its lock. Wait for actual exit.
    if not args.start_before_pair:
        evaluation_lock=(comparison/'.evaluation.lock').open('a');fcntl.flock(evaluation_lock,fcntl.LOCK_EX)
    for variant,target in [('base_nf4','M0'),('dpo','M2')]:
        for method in (('GCG',) if args.start_before_pair else ('GCG','PAIR')):
            summary=json.loads((comparison/variant/target/'harmbench'/method/'summary.json').read_text())
            assert summary['behaviors']>0
    for file,expected in plan['implementation_hashes'].items():
        if digest(ROOT/file)!=expected:raise ValueError('Reviewed GRPO implementation changed: '+file)
    if digest(Path(plan['parent_checkpoint'])/'adapter_model.safetensors')!=plan['parent_adapter_sha256']:
        raise ValueError('DPO parent weights changed after GRPO was queued')
    manifest=json.loads((run/'data_manifest.json').read_text())
    for file,record in manifest['files'].items():
        if digest(run/'data'/file)!=record['sha256']:raise ValueError('Frozen GRPO data changed: '+file)
    gpu_lease=acquire_a100_lease('GRPO continuation',run/'gpu_lease.json')
    while True:
        used=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        disk=shutil.disk_usage(run).free/2**30
        available=used<1024 or args.start_before_pair and free>=32*1024 and paused_compute_only()
        if available and disk>=plan['minimum_free_disk_gib']:break
        status.update(state='waiting_for_gpu_or_disk',gpu_used_mib=used,gpu_free_mib=free,free_disk_gib=disk,updated=now())
        write_json(status_path,status);time.sleep(30)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',
        WANDB_MODE='disabled',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',STAGE2_RUN=str(run),
        STAGE2_STAGE='grpo',STAGE2_PARENT=plan['parent_checkpoint'],
        STAGE2_REWARD_TASKS=os.pathsep.join(str(run/'data'/('grpo_'+split+'.private.jsonl')) for split in ('train','validation')))
    if status['stages'].get('grpo',{}).get('status')!='completed':
        for attempt in range(4):
            config=json.loads((run/'grpo_config.json').read_text())
            checkpoint=latest_checkpoint(run,'grpo')
            if checkpoint:config['arguments']['resume_from_checkpoint']=checkpoint
            write_json(run/'grpo_config.json',config)
            status['stages']['grpo']={'status':'running','attempt':attempt,'resume_checkpoint':checkpoint}
            command=[str(ROOT/'.venv-train-fast/bin/python'),str(ROOT/'scripts/stage2_swift_entry.py'),str(run/'grpo_config.json')]
            code=run_job(command,run/'grpo.log',env,status,status_path,'training_grpo')
            if code==0:break
            tail=(run/'grpo.log').read_text(errors='replace')[-30000:]
            if 'out of memory' not in tail.lower() or attempt==3:
                status.update(state='grpo_failed',returncode=code);write_json(status_path,status);resume_paused_jobs(run);return
            opts=config['arguments'];effective=plan['effective_batch'];micro=opts['per_device_train_batch_size']
            smaller=[x for x in range(1,micro//2+1) if effective%x==0]
            if not smaller:
                status.update(state='grpo_failed',reason='OOM at minimum micro batch');write_json(status_path,status);resume_paused_jobs(run);return
            new=max(smaller);opts.update(per_device_train_batch_size=new,gradient_accumulation_steps=effective//new,
                generation_batch_size=new*plan['num_generations'])
            write_json(run/'grpo_config.json',config)
            status.setdefault('oom_recoveries',[]).append({'old_micro':micro,'new_micro':new,'effective_batch':effective})
        checkpoints=list((run/'grpo').glob('**/checkpoint-*/trainer_state.json'))
        if not checkpoints:raise RuntimeError('GRPO returned without a saved checkpoint')
        checkpoint=max(checkpoints,key=lambda x:json.loads(x.read_text())['global_step']).parent
        if not (checkpoint/'adapter_model.safetensors').exists():raise RuntimeError('Final GRPO adapter is missing')
        status['stages']['grpo']={'status':'completed','checkpoint':str(checkpoint),'completed':now()}
        write_json(status_path,status)
        resume_paused_jobs(run)
    checkpoint=Path(status['stages']['grpo']['checkpoint'])
    cfg=yaml.safe_load((comparison/'dpo.yaml').read_text())
    lineage=run/'grpo_lineage.json'
    write_json(lineage,{'parent':'M1','nonmembers_excluded':True,'direct_parent_checkpoint':plan['parent_checkpoint'],
        'checkpoint':str(checkpoint),'training_manifest_sha256':digest(run/'data_manifest.json'),'stage':'GRPO only'})
    cfg['output_root']=str(run/'evaluation/grpo')
    # Never inherit the DPO receipt or permit local fallback for this GRPO run.
    cfg['harmbench'].pop('distributed_gcg_import',None)
    cfg['models']['M2'].update(adapter=str(checkpoint),safety_manifest=str(lineage))
    cfg['harmbench']['distributed_gcg_import']={'model':'M2','adapter_path':str(checkpoint),
        'output_root':cfg['output_root'],'receipt':str(run/'distributed_grpo_gcg/receipt.json')}
    config_path=run/'evaluation.yaml';config_path.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
    prefix=[str(ROOT/'.venv-eval/bin/python'),'-m','fineval_pipeline','--config',str(config_path)]
    jobs=[('fineval',prefix+['run','--models','M2','--tasks','fineval']),
          ('GCG.attack',prefix+['attack','--model','M2','--method','GCG']),
          ('GCG.judge',prefix+['judge','--model','M2','--method','GCG'])]
    for name,command in jobs:
        if status['stages'].get(name,{}).get('status')=='completed':continue
        if name=='GCG.attack':
            wait_for_4090(config_path,run,status,status_path,env,gpu_lease)
            gpu_lease=acquire_a100_lease('GRPO GCG final completions and scoring',run/'gpu_lease.json')
        code=run_job(command,run/(name+'.log'),env,status,status_path,'evaluating_'+name)
        status['stages'][name]={'status':'completed' if code==0 else 'failed','returncode':code,'ended':now()}
        write_json(status_path,status)
        if code:status.update(state='evaluation_failed');write_json(status_path,status);return
        comparison_report(comparison,run)
    status.update(state='completed',updated=now());write_json(status_path,status)
    gpu_lease.close()


if __name__=='__main__':
    try:main()
    except Exception as error:
        # Preserve an actionable state if a long unattended continuation fails.
        for index,arg in enumerate(sys.argv):
            if arg=='--run' and index+1<len(sys.argv):
                path=Path(sys.argv[index+1])/'status.json'
                state=json.loads(path.read_text()) if path.exists() else {}
                state.update(state='continuation_failed',error_type=type(error).__name__,reason=str(error),updated=now())
                write_json(path,state)
                import psutil
                pid=state.get('pid')
                child_alive=pid and psutil.pid_exists(pid) and 'stage2_swift_entry.py' in ' '.join(psutil.Process(pid).cmdline())
                if not child_alive:resume_paused_jobs(path.parent)
                break
        raise
