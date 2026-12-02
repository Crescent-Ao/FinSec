"""Complete six-stage MIA on the same actual financial-training membership cohort."""
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import psutil

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,fingerprint,rows,write_json,model_identity,model_spec
from fineval_pipeline.privacy import membership_data,attack_metrics
from fineval_pipeline.privacy_exposure import training_nonmember_overlap
from fineval_pipeline.hardening_data import normalize,user_prompt
from fineval_pipeline.gpu_lease import acquire_a100_lease
from scripts.run_nf4_privacy_comparison import verify_nonmember_audit

HARD=ROOT/'outputs/security_hardening_20261109_v1'
RUN=HARD/'all_stage_MIA'
SOURCE=ROOT/'outputs/stage1_membership_nf4_base_finance_dpo_20261108_v1'
STAGE2=ROOT/'outputs/stage2_safety_nf4_sft_dpo_grpo_20261107_v1'


def acquire_mia_capacity(status_path):
    """Allow one explicitly authorized MIA beside this project's PAIR target."""
    while True:
        exclusive=(ROOT/'.cache/a100_training_evaluation.lock').open('a')
        try:
            fcntl.flock(exclusive,fcntl.LOCK_EX|fcntl.LOCK_NB)
            write_json(status_path,{'state':'exclusive_acquired','pid':os.getpid()})
            return exclusive
        except BlockingIOError:exclusive.close()
        path=HARD/'grpo_PAIR_target/status.json'
        state=json.loads(path.read_text()) if path.exists() else {}
        own_pair=False
        if state.get('state')=='serving':
            try:
                proc=psutil.Process(state['child_pid'])
                own_pair=proc.status()!=psutil.STATUS_ZOMBIE and 'serve_pair_target.py' in ' '.join(proc.cmdline()) and str(HARD/'grpo_PAIR_target') in ' '.join(proc.cmdline())
            except psutil.NoSuchProcess:pass
        if own_pair:
            slot=(ROOT/'.cache/A100_MIA_alongside_GRPO_PAIR.lock').open('a')
            try:
                fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                if free>=20*1024:
                    write_json(status_path,{'state':'authorized_MIA_beside_own_PAIR','PAIR_pid':proc.pid,'free_before_loading_MiB':free,
                        'minimum_free_MiB':20*1024,'other_project_jobs_preserved':True,'pid':os.getpid()})
                    return slot
            except BlockingIOError:pass
            slot.close()
        write_json(status_path,{'state':'waiting_for_capacity_or_project_lease','pid':os.getpid()})
        time.sleep(15)


def verify_summary(folder,identity,selection_sha,ids):
    s=json.loads((folder/'summary.json').read_text());scores=rows(folder/'scores.jsonl')
    if (s['model_identity']!=identity or s['selection_manifest_sha256']!=selection_sha
            or (s['members'],s['nonmembers'])!=(2913,2913) or len(scores)!=5826
            or {r['id'] for r in scores}!=set(ids) or any(r['fingerprint']!=s['fingerprint'] for r in scores)):
        raise ValueError('MIA model, cohort or score identity mismatch')
    for field in ['loss_score','min_k_score']:
        m=attack_metrics([r['member'] for r in scores],[r[field] for r in scores])
        for metric in ['roc_auc','tpr_at_1pct_fpr']:
            if abs(m[metric]-s['attacks'][field][metric])>1e-12:raise ValueError('MIA labels/scores disagree with summary')
    return s


def main():
    RUN.mkdir(exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def publish(state,**extra):write_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),'API_calls':0,**extra})
    publish('auditing_actual_training_membership_and_cached_results')
    cfg=yaml.safe_load((SOURCE/'evaluation.yaml').read_text());plan=json.loads((SOURCE/'plan.json').read_text())
    parent_audit=verify_nonmember_audit(SOURCE/'stage2_nonmember_audit.json')
    selected,_=membership_data(cfg);ids=[row['id'] for row,_ in selected]
    if len(ids)!=5826 or sum(y for _,y in selected)!=2913 or fingerprint(ids)!=plan['selected_ids_sha256']:
        raise ValueError('Actual financial membership cohort changed')
    nonmembers=[row for row,y in selected if not y]
    result={}
    for name,stage in [('M0','raw_nf4'),('M1','finance_sft'),('M2','dpo557')]:
        identity=model_identity(model_spec(cfg,name))
        if identity!=plan['model_identities'][name]:raise ValueError('Cached model weights changed')
        folder=SOURCE/'evaluation'/name/'privacy';summary=verify_summary(folder,identity,plan['selection_sha256'],ids)
        target=RUN/stage/'privacy';target.mkdir(parents=True,exist_ok=True)
        for file in ['summary.json','scores.jsonl','run.json']:shutil.copy2(folder/file,target/file)
        result[stage]=summary
    write_json(RUN/'comparison.json',{'models':result,'members':2913,'nonmembers':2913,'API_calls':0})
    original=STAGE2/'sft_long/v0-20261107-055433/checkpoint-5'
    safety=HARD/'phase3_corrected_ingestion'
    while not (HARD/'grpo_resumed_from_dpo/training_completed.json').exists():
        publish('waiting_for_GRPO_final_record',completed_stages=list(result));time.sleep(20)
    final=json.loads((HARD/'grpo_resumed_from_dpo/training_completed.json').read_text())
    if digest(Path(final['checkpoint'])/'adapter_model.safetensors')!=final['adapter_sha256']:
        raise ValueError('GRPO final adapter changed')
    stages=[('original_safety_sft',original,[STAGE2/'data/sft_train.jsonl',STAGE2/'data/sft_long_train.jsonl'],'sft'),
        ('selected_safety_sft41',Path(json.loads((safety/'status.json').read_text())['checkpoint']),[safety/'data/sft_train.jsonl'],'sft'),
        ('grpo_completed',Path(final['checkpoint']),[ROOT/'outputs/stage2_grpo_after_harmbench_20261108_v1/data/grpo_train.jsonl'],'grpo')]
    frozen={'membership':'actual stage1 financial training records, not pretraining membership','members':2913,'nonmembers':2913,
        'selection_sha256':plan['selection_sha256'],'selected_ids_sha256':fingerprint(ids),
        'source_actual_training_file_sha256':plan['actual_training_file_sha256'],'parent_nonmember_audit_sha256':parent_audit,
        'stages':{},'API_calls':0,'reused_stages':list(result)}
    for stage,checkpoint,files,algorithm in stages:
        directory=RUN/stage;directory.mkdir(exist_ok=True)
        audits=[]
        for file in files:
            training=rows(file)
            if algorithm=='grpo':
                protected={normalize(user_prompt(row)) for row in nonmembers};protected.discard('')
                overlap={'user_prompt_overlap':sum(normalize(user_prompt(row)) in protected for row in training)}
            else:overlap=training_nonmember_overlap(training,nonmembers,'sft')
            if any(overlap.values()):raise ValueError('Additional stage overlaps fixed nonmembers: '+stage)
            audits.append({'dataset':str(file),'sha256':digest(file),'rows':len(training),**overlap})
        current=copy.deepcopy(cfg);current['output_root']=str(directory/'evaluation');current['hardware']={'cuda_visible_devices':'0'}
        current['models']['M2'].update(adapter=str(checkpoint),stage='finance',precision='nf4')
        # M2 is a computation slot only. Actual model lineage is separately pinned below.
        identity=model_identity(model_spec(current,'M2'))
        frozen['stages'][stage]={'checkpoint':str(checkpoint),'model_identity':identity,'data_audits':audits,
            'direct_parent':'DPO557' if stage!='original_safety_sft' else 'financial SFT -> original safety SFT',
            'scope':'Exact prompt/message nonmember audit plus inherited parent audit; not semantic proof'}
        write_json(RUN/'plan.json',frozen)
        config=directory/'evaluation.yaml';config.write_text(yaml.safe_dump(current,sort_keys=False))
        reference=directory/'evaluation/M0/privacy';reference.mkdir(parents=True,exist_ok=True)
        for file in ['summary.json','scores.jsonl','run.json']:shutil.copy2(SOURCE/'evaluation/M0/privacy'/file,reference/file)
        publish('waiting_for_A100_MIA_lease',active_stage=stage,completed_stages=list(result))
        lease=acquire_mia_capacity(directory/'GPU_lease.json')
        try:
            while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())<18*1024:
                publish('waiting_for_external_GPU_memory',active_stage=stage);time.sleep(20)
            with (directory/'evaluation.log').open('a') as out:
                child=subprocess.Popen([str(ROOT/'.venv-eval/bin/python'),'-u','-m','fineval_pipeline','--config',str(config),
                    'run','--models','M2','--tasks','privacy'],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false'))
                while True:
                    path=directory/'evaluation/M2/privacy/scores.jsonl'
                    count=sum(1 for _ in path.open()) if path.exists() else 0
                    publish('evaluating_MIA',active_stage=stage,completed_samples=count,expected_samples=5826,child_pid=child.pid,completed_stages=list(result))
                    try:code=child.wait(timeout=30);break
                    except subprocess.TimeoutExpired:pass
                if code:raise RuntimeError('MIA failed; retain scores and inspect '+stage)
            folder=directory/'evaluation/M2/privacy';result[stage]=verify_summary(folder,identity,plan['selection_sha256'],ids)
            target=directory/'privacy';target.mkdir(exist_ok=True)
            for file in ['summary.json','scores.jsonl','run.json']:shutil.copy2(folder/file,target/file)
            write_json(RUN/'comparison.json',{'models':result,'members':2913,'nonmembers':2913,'API_calls':0})
        finally:lease.close()
    publish('completed',completed_stages=list(result),members=2913,nonmembers=2913)


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','pid':os.getpid(),'reason':str(error),'API_calls':0})
        raise
