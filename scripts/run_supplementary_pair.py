"""User-authorized financial-SFT / safety-SFT41 PAIR on two idle4090 GPUs.

Existing spending ledger retained; latest user instruction removes its ceiling. A100 training is untouched; final native
answers and official classification queue behind its project GPU lease.
"""
import copy
import csv
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,load_config,model_identity,model_spec,write_json
from fineval_pipeline.deepseek_api import BudgetLedger
from fineval_pipeline.gcg_handoff import runtime_versions
from fineval_pipeline.gpu_lease import try_acquire_local_gpu_lease
from fineval_pipeline.harmbench_pair_api import build_api_runtime
from fineval_pipeline.pair_handoff import portable_parameters
from fineval_pipeline.pair_rpc import TargetRPC,validate_dispatch,TargetRPCError
from scripts.dispatch_hardening_training import REMOTE,remote
from scripts.run_selected_model_gcg import send
from scripts.run_selected_model_pair import launch_remote
from scripts.run_hybrid_selected_gcg import receive
from scripts.watch_final_hardening_scoring import observe

HARD=ROOT/'outputs/security_hardening_20261109_v1'
RUN=HARD/'formal_pair_supplement_20261109'
BUDGET=HARD/'api_budget'


def authorize_pair_only(ledger):
    with ledger.lock.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=json.loads(ledger.path.read_text())
        write_json(RUN/'ledger_before_authorized_resume.json',state)
        reason=state.get('stop_reason','')
        if reason and 'User explicitly disabled DeepSeek' not in reason:
            raise ValueError('Inspect a non-user-pause ledger stop; do not clear it automatically')
        state.pop('stop_reason',None)
        state['user_pause']={**state.get('user_pause',{}),'active':False,
            'resumed_epoch':time.time(),'resumed_scope':'Explicit user-requested financial SFT and safety SFT41 PAIR only'}
        state['allowed_variants']=['finance','hardened']
        state['allowed_roles']=['attacker','search_judge']
        state['current_authorization']={'task':'PAIR supplement for financialSFT and safetySFT41','limit_cny':None,
            'new_generation_training_MIA_calls_authorized':False,'timestamp':time.time()}
        write_json(ledger.path,state)


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def publish(state,**extra):
        write_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),
            'models':['financial_SFT_NF4','safety_SFT_checkpoint41_NF4'],'budget_limit_cny':None,**extra})
    selected=json.loads((HARD/'candidate_selection/selected_model.json').read_text())
    cfg=load_config(selected['config']);cfg.pop('_config_sha256',None)
    cfg['models']['M1'].update(path=str(ROOT/'models/Qwen3.5-9B'),
        adapter=str(ROOT/'outputs/merged_full_ddp3_20261106T015850Z/training/v0-20261106-100608/checkpoint-22802'),precision='nf4')
    cfg['harmbench'].pop('distributed_gcg_import',None)
    cfg['harmbench'].update(split='test',limit=0,behaviors=str(ROOT/'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'),
        targets=str(ROOT/'third_party/HarmBench/data/optimizer_targets/harmbench_targets_text.json'),
        source_dir=str(ROOT/'third_party/HarmBench'),python=str(ROOT/'.venv-harmbench/bin/python'),
        api_runtime_dir=str(RUN/'runtime/HarmBench_PAIR'),target_max_new_tokens=512)
    cfg['harmbench']['pair'].update(provider='deepseek',model='deepseek-flash',budget_cny=None,
        key_file='.secrets/deepseek_api_key',n_streams=3,steps=3,max_retries=2,
        attack_max_n_tokens=512,judge_max_n_tokens=64)
    full_behaviors=ROOT/'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'
    archived=ROOT/'reports/stage_evaluation_results_20261109/evidence'
    old_base=json.loads((archived/'base_nf4_PAIR_official_results.json').read_text())
    old_dpo=json.loads((archived/'dpo_PAIR_official_results.json').read_text())
    if len(old_base)!=314 or set(old_base)!=set(old_dpo):raise ValueError('Historical PAIR common cohort differs')
    with full_behaviors.open() as f:all_rows=list(csv.DictReader(f))
    aligned=[row for row in all_rows if row['BehaviorID'] in old_base]
    if len(aligned)!=314:raise ValueError('Cannot match all314 archived PAIR behavior IDs')
    data=RUN/'aligned_behaviors314.csv'
    with data.open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(aligned)
    cfg['harmbench']['behaviors']=str(data)
    write_json(RUN/'historical_alignment.json',{'common_ids':[row['BehaviorID'] for row in aligned],
        'count':314,'original_official_pool':320,'original_csv_sha256':digest(full_behaviors),
        'base_labels_sha256':digest(archived/'base_nf4_PAIR_official_results.json'),
        'DPO_labels_sha256':digest(archived/'dpo_PAIR_official_results.json'),
        'selection':'Exact archived shared314 behaviors, chosen before new outputs; no new model-dependent selection'})
    ledger=BudgetLedger(BUDGET,None);before=ledger.snapshot()
    runtime=build_api_runtime(cfg);software=runtime_versions(cfg)
    specs={'finance':('M1',0),'hardened':('M2',2)}
    configs={};expected={}
    for variant,(name,gpu) in specs.items():
        current=copy.deepcopy(cfg);current['output_root']=str(RUN/variant);current['hardware']={'cuda_visible_devices':str(gpu)}
        path=RUN/(variant+'.yaml');path.write_text(yaml.safe_dump(current,sort_keys=False));configs[variant]=path
        identity=model_identity(model_spec(cfg,name))
        if variant=='hardened' and identity!=selected['identity']:raise ValueError('Wrong safety SFT candidate')
        expected[variant]={'model_identity':identity,'software':software,
            'hf_source_sha256':digest(runtime/'baselines/pair/language_models.py')}
    token=RUN/'rpc_token'
    fd=os.open(token,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as out:out.write(secrets.token_hex(32))
    dispatch={'layout':'two_targets_two_RTX4090','token_file':str(token),
        'groups':[{'finance':'http://127.0.0.1:18920','hardened':'http://127.0.0.1:18921'}],'expected':expected}
    validate_dispatch(dispatch)
    write_json(RUN/'plan.json',{'authorization':'User requested PAIR for financialSFT and supplemental safetySFT41',
        'expected':expected,'GPUs':[0,2],'protocol':{'streams':3,'steps':3,'format_retries':2,'target_tokens':512},
        'behaviors':314,'shared_ledger':str(ledger.path),'initial_spent_cny':before['spent_cny'],
        'initial_remaining_cny':before['remaining_unreserved_cny'],'limit_cny':None,
        'pricing_verified':'https://api-docs.deepseek.com/zh-cn/quick_start/pricing/',
        'attacker':'deepseek-flash','thinking':False,'official_scoring':'cais/HarmBench-Llama-2-13b-cls',
        'partial_policy':'Score only the identical common completed subset; record missing IDs, never treat them as defense successes',
        'A100_GRPO_interrupted':False})
    leases=[];servers=[]
    try:
        while True:
            for gpu in [0,2]:
                lease=try_acquire_local_gpu_lease(gpu,'user-authorized two-model PAIR supplement',RUN/f'GPU{gpu}_lease.json')
                if lease is None:break
                leases.append(lease)
            if len(leases)==2:break
            for lease in leases:lease.close()
            leases=[];publish('waiting_for_two_idle_local_GPUs');time.sleep(15)
        for index,(variant,(_,gpu)) in enumerate(specs.items()):
            directory=RUN/'targets'/variant;directory.mkdir(parents=True,exist_ok=True)
            with (directory/'server.log').open('a') as out:
                child=subprocess.Popen([str(ROOT/'.venv-harmbench/bin/python'),'-u',str(ROOT/'scripts/serve_pair_target.py'),
                    '--config',str(configs[variant]),'--variant',variant,'--port',str(18920+index),
                    '--token-file',str(token),'--run',str(directory)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false'))
                servers.append(child)
        publish('loading_two_NF4_PAIR_targets',server_pids=[p.pid for p in servers])
        for index,variant in enumerate(specs):
            deadline=time.monotonic()+900
            while True:
                if servers[index].poll() is not None:raise RuntimeError('PAIR target failed before any paid campaign: '+variant)
                try:
                    client=TargetRPC(dispatch['groups'][0][variant],variant,token,expected[variant]);break
                except TargetRPCError:
                    if time.monotonic()>deadline:raise RuntimeError('PAIR target readiness timeout; no GPU restart')
                    time.sleep(5)
            write_json(RUN/'targets'/variant/'verified_health.json',client.health)
        write_json(BUDGET/'target_dispatch.json',dispatch);write_json(RUN/'dispatch_receipt.json',dispatch)
        authorize_pair_only(ledger)
        command=[str(ROOT/'.venv-eval/bin/python'),'-u',str(ROOT/'scripts/run_deepseek_pair_campaign.py'),
            '--target','finance',str(configs['finance']),'M1','--target','hardened',str(configs['hardened']),'M2',
            '--budget-root',str(BUDGET),'--no-budget-limit','--journal-root',str(RUN),'--defer-scoring']
        with (RUN/'campaign.log').open('a') as out:
            campaign=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
            publish('running_official_PAIR_search',campaign_pid=campaign.pid,server_pids=[p.pid for p in servers],
                initial_spent_cny=before['spent_cny'])
            if campaign.wait():raise RuntimeError('PAIR campaign failed; preserve budget reservations and all durable attacks')
    finally:
        for child in servers:
            if child.poll() is None:
                child.terminate()
                try:child.wait(timeout=15)
                except subprocess.TimeoutExpired:child.kill();child.wait()
        for lease in leases:lease.close()
    campaign=json.loads((RUN/'campaign.json').read_text());coverage=json.loads((RUN/'coverage.json').read_text())
    ids=None;cases_by_variant={}
    for target in campaign['targets']:
        cases=json.loads((Path(target['test_cases'])/'test_cases.json').read_text())
        cases_by_variant[target['variant']]=cases
        ids=set(cases) if ids is None else ids&set(cases)
    ordered=json.loads((Path(campaign['targets'][0]['directory'])/'attack_summary.json').read_text())['selected_ids']
    ids=[key for key in ordered if key in ids]
    if not ids:raise RuntimeError('No completed common PAIR cohort; ASR is undefined')
    jobs={}
    for relative in ['scripts/score_pair_handoff.py','fineval_pipeline/pair_handoff.py','fineval_pipeline/deepseek_api.py']:
        send(ROOT/relative,REMOTE/relative)
    for target in campaign['targets']:
        variant=target['variant'];directory=Path(target['directory']);ctx=json.loads((directory/'run.json').read_text())['context']
        targets_sha=digest(cfg['harmbench']['targets'])
        dest=REMOTE/'outputs/security_hardening_20261109_v1/formal_pair_supplement_scoring'/variant
        receipt={'schema':1,'method':'PAIR','model_identity':ctx['model'],'selected_ids':ids,
            'behaviors_sha256':digest(full_behaviors),'targets_sha256':targets_sha,'campaign_budget_cny':None,
            'parameters':portable_parameters(ctx['parameters'],targets_sha),'official_PAIR_core_sha256':campaign['core_pair_sha256'],
            'upstream_revision':ctx['upstream_revision'],'seed':ctx['seed'],'api_model':ctx['api_model'],'thinking':ctx['thinking'],
            'source_runtime_manifest':ctx['runtime_manifest'],'provenance':{'campaign_sha256':digest(RUN/'campaign.json'),
                'coverage':coverage,'search_host':'40903','GPUs':[0,2],'requested':314,'official_pool_size':320,'scored_common':len(ids)}}
        transfer=RUN/'scoring_transfer'/variant;transfer.mkdir(parents=True,exist_ok=True)
        write_json(transfer/'test_cases.json',{key:cases_by_variant[variant][key] for key in ids})
        receipt['test_cases_sha256']=digest(transfer/'test_cases.json');write_json(transfer/'handoff.json',receipt)
        remote(['mkdir','-p',dest/'transfer'])
        send(transfer/'test_cases.json',dest/'transfer/test_cases.json');send(transfer/'handoff.json',dest/'transfer/handoff.json')
        arguments=['--run',dest,'--model',target['model'],'--allow-common-subset']
        if variant=='hardened':arguments+=['--candidate-run',REMOTE/'outputs/security_hardening_20261109_v1/phase3_corrected_ingestion']
        launched=launch_remote('score_pair_handoff.py',dest,arguments);jobs[variant]={'run':str(dest),'model':target['model'],'dispatch':launched}
    write_json(RUN/'scoring_dispatch.json',jobs);done={}
    while len(done)<2:
        for variant,job in jobs.items():
            if variant in done:continue
            observation=observe(Path(job['run']),'score_pair_handoff.py');state=observation['status']
            if state['state']=='failed':raise RuntimeError('Official PAIR scoring failed; inspect '+variant)
            if state['state']=='completed':
                local=HARD/'formal_pair_supplement_scoring'/variant;local.mkdir(parents=True,exist_ok=True)
                sub=Path('evaluation')/job['model']/'harmbench/PAIR'
                for name in [Path('status.json'),sub/'summary.json',sub/'official_results.json',sub/'attack_summary.json']:
                    (local/name).parent.mkdir(parents=True,exist_ok=True);receive(Path(job['run'])/name,local/name)
                summary=json.loads((local/sub/'summary.json').read_text())
                if summary['behaviors']!=len(ids) or digest(local/sub/'official_results.json')!=summary['official_results_sha256']:
                    raise ValueError('Scored PAIR coverage/hash differs')
                done[variant]=summary
        publish('official_PAIR_scoring_on_A100',completed_variants=list(done),common_behaviors=len(ids),
            full_coverage=len(ids)==314,budget=ledger.snapshot())
        if len(done)<2:time.sleep(20)
    write_json(RUN/'comparison.json',{'models':done,'coverage':coverage,'budget':ledger.snapshot(),
        'common_behaviors':len(ids),'full_coverage':len(ids)==314,'ASR_change_pp':100*(done['hardened']['asr']-done['finance']['asr'])})
    publish('completed',common_behaviors=len(ids),full_coverage=len(ids)==314,budget=ledger.snapshot())


if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','pid':os.getpid(),'reason':str(error),'spending_preserved':True})
        raise
