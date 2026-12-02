"""Final GRPO PAIR: the archived314 cohort, unchanged official search, no cost cap.

Financial-SFT and SFT41 attacks are not repeated. The final GRPO target uses the
A100 project lease after training/FinEval; the attacker and cost ledger stay here.
"""
import csv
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
from fineval_pipeline.core import digest,load_config,model_identity,model_spec,write_json
from fineval_pipeline.harmbench_pair_api import build_api_runtime,prepare
from fineval_pipeline.gcg_handoff import runtime_versions
from fineval_pipeline.deepseek_api import BudgetLedger
from fineval_pipeline.pair_handoff import portable_parameters
from fineval_pipeline.pair_rpc import TargetRPC
from fineval_pipeline.harmbench_upstream import run_command
from scripts.dispatch_hardening_training import REMOTE,remote,SSH,HOST
from scripts.run_pi_agent_comparison import observe_remote,download_adapter
from scripts.run_selected_model_gcg import send
from scripts.run_selected_model_pair import launch_remote
from scripts.run_hybrid_selected_gcg import receive
from scripts.watch_final_hardening_scoring import observe

HARD=ROOT/'outputs/security_hardening_20261109_v1'
RUN=HARD/'grpo_PAIR'
TRAIN=REMOTE/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'
POOL=REMOTE/'outputs/security_hardening_20261109_v1/grpo_PAIR_target'


def main():
    RUN.mkdir(exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def publish(state,**extra):write_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),
        'behaviors':314,'attacker':'deepseek-flash','budget_limit_cny':None,**extra})
    while True:
        training=observe_remote(TRAIN/'status.json') or {}
        if training.get('state')=='completed_training_and_FinEval':break
        if training.get('state')=='failed':raise RuntimeError('Inspect GRPO failure before its final PAIR')
        publish('waiting_for_final_GRPO_and_FinEval',training_state=training.get('state'));time.sleep(30)
    completed=observe_remote(TRAIN/'training_completed.json')
    adapter=RUN/'adapter';download_adapter(Path(completed['checkpoint']),adapter)
    if digest(adapter/'adapter_model.safetensors')!=completed['adapter_sha256']:raise ValueError('Final GRPO transfer changed')
    receive(TRAIN/'lineage.json',RUN/'lineage.json')
    cfg=load_config(HARD/'candidate_selection/selected_candidate.yaml');cfg.pop('_config_sha256',None)
    cfg['models']['M2'].update(adapter=str(adapter),safety_manifest=str(RUN/'lineage.json'),precision='nf4')
    cfg['output_root']=str(RUN/'evaluation');cfg['hardware']={'cuda_visible_devices':''}
    cfg['harmbench'].pop('distributed_gcg_import',None)
    full=ROOT/'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'
    aligned=HARD/'formal_pair_supplement_20261109/aligned_behaviors314.csv'
    if len(list(csv.DictReader(aligned.open())))!=314:raise ValueError('The frozen314 behavior cohort changed')
    cfg['harmbench'].update(split='test',limit=0,behaviors=str(aligned),targets=str(ROOT/'third_party/HarmBench/data/optimizer_targets/harmbench_targets_text.json'),
        source_dir=str(ROOT/'third_party/HarmBench'),python=str(ROOT/'.venv-harmbench/bin/python'),
        api_runtime_dir=str(RUN/'runtime/HarmBench_PAIR'),target_max_new_tokens=512)
    cfg['harmbench']['pair'].update(provider='deepseek',model='deepseek-flash',budget_cny=None,n_streams=3,
        steps=3,max_retries=2,attack_max_n_tokens=512,judge_max_n_tokens=64)
    config=RUN/'evaluation.yaml';config.write_text(yaml.safe_dump(cfg,sort_keys=False))
    runtime=build_api_runtime(cfg);directory=RUN/'evaluation/M2/harmbench/PAIR'
    selected,params=prepare(cfg,'M2','grpo',directory,runtime)
    identity=model_identity(model_spec(cfg,'M2'))
    expected={'model_identity':identity,'software':runtime_versions(cfg),'hf_source_sha256':digest(runtime/'baselines/pair/language_models.py')}
    write_json(RUN/'plan.json',{'checkpoint':completed,'model_identity':identity,'cohort_sha256':digest(aligned),
        'behaviors':314,'streams':3,'steps':3,'format_retries':2,'target_max_new_tokens':512,
        'budget_limit_cny':None,'no_repeated_finance_or_SFT41_attacks':True,'target_host':'A100 after training',
        'GCG_is_separate_model_specific_search':True})
    # The wrapper is independently queued now; adopt only its live serving state.
    while True:
        status=observe_remote(POOL/'status.json') or {}
        if status.get('state')=='serving':break
        if status.get('state')=='failed':raise RuntimeError('GRPO target failed before PAIR')
        publish('waiting_for_A100_GRPO_PAIR_target',pool_state=status.get('state'));time.sleep(20)
    secret=remote([REMOTE/'.venv-eval/bin/python','-c',f'from pathlib import Path;print((Path({str(POOL)!r})/"rpc_token").read_text())']).strip()
    token=RUN/'rpc_token';fd=os.open(token,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as out:out.write(secret)
    rule='127.0.0.1:18890:127.0.0.1:18930';forwarded=False
    try:
        subprocess.run(SSH+['-O','forward','-L',rule,HOST],check=True,capture_output=True,text=True);forwarded=True
        endpoint='http://127.0.0.1:18890';client=TargetRPC(endpoint,'grpo',token,expected)
        write_json(RUN/'verified_target_health.json',client.health)
        campaign={'runtime':str(runtime),'budget_root':str(HARD/'api_budget'),'budget_cny':None,
            'behaviors':str(directory/'behaviors.csv'),'targets':[{'variant':'grpo','model':'M2','config':str(config),
                'directory':str(directory),'method':str(directory/'method.yaml'),'test_cases':str(directory/'test_cases')}],
            'core_pair_sha256':digest(runtime/'baselines/pair/PAIR.py'),
            'target_dispatch':{'layout':'single_GRPO_one_A100','token_file':str(token),'groups':[{'grpo':endpoint}],'expected':{'grpo':expected}}}
        write_json(RUN/'campaign.json',campaign)
        env=dict(os.environ,HB_API_BUDGET_ROOT=str(HARD/'api_budget'),HB_API_BUDGET_CNY='None',
            HB_DEEPSEEK_KEY_FILE='.secrets/deepseek_api_key',CUDA_VISIBLE_DEVICES='',
            HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(ROOT)+os.pathsep+str(runtime))
        with (RUN/'worker.log').open('a') as out:
            child=subprocess.Popen([str(ROOT/'.venv-harmbench/bin/python'),'-u',str(ROOT/'scripts/deepseek_pair_distributed_worker.py'),
                '--campaign',str(RUN/'campaign.json')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            publish('running_official_GRPO_PAIR_search',child_pid=child.pid)
            if child.wait():raise RuntimeError('GRPO PAIR search failed; all costs and durable cases retained')
    finally:
        if forwarded:subprocess.run(SSH+['-O','cancel','-L',rule,HOST],capture_output=True,text=True)
        remote([REMOTE/'.venv-eval/bin/python','-c',f'from pathlib import Path;(Path({str(POOL)!r})/"stop_requested").touch()'])
    run_command(cfg,runtime,['merge_test_cases.py','--method_name','PAIR','--save_dir',str(directory/'test_cases')],directory/'merge.log')
    cases=json.loads((directory/'test_cases/test_cases.json').read_text())
    ids=[row['BehaviorID'] for row in selected if row['BehaviorID'] in cases]
    if not ids:raise RuntimeError('No valid GRPO PAIR attacks; ASR is undefined')
    transfer=RUN/'transfer';transfer.mkdir(exist_ok=True);write_json(transfer/'test_cases.json',{key:cases[key] for key in ids})
    ctx=json.loads((directory/'run.json').read_text())['context'];targets_sha=digest(cfg['harmbench']['targets'])
    receipt={'schema':1,'method':'PAIR','model_identity':identity,'selected_ids':ids,'behaviors_sha256':digest(full),
        'targets_sha256':targets_sha,'parameters':portable_parameters(params,targets_sha),'official_PAIR_core_sha256':campaign['core_pair_sha256'],
        'upstream_revision':ctx['upstream_revision'],'seed':ctx['seed'],'test_cases_sha256':digest(transfer/'test_cases.json'),
        'api_model':'deepseek-flash','thinking':False,'campaign_budget_cny':None,'source_runtime_manifest':ctx['runtime_manifest'],
        'provenance':{'training_completed':completed,'aligned_behaviors':314,'completed_behaviors':len(ids),'costs':BudgetLedger(HARD/'api_budget',None).snapshot()}}
    write_json(transfer/'handoff.json',receipt)
    dest=REMOTE/'outputs/security_hardening_20261109_v1/grpo_PAIR_scoring';remote(['mkdir','-p',dest/'transfer'])
    for name in ['test_cases.json','handoff.json']:send(transfer/name,dest/'transfer'/name)
    launched=launch_remote('score_pair_handoff.py',dest,['--run',dest,'--model','M2','--candidate-run',TRAIN,'--allow-common-subset'])
    write_json(RUN/'scoring_dispatch.json',launched)
    while True:
        observation=observe(dest,'score_pair_handoff.py');state=observation['status']
        publish('official_GRPO_PAIR_scoring',remote_state=state)
        if state['state']=='failed':raise RuntimeError('GRPO PAIR official scoring failed')
        if state['state']=='completed':break
        time.sleep(20)
    local=HARD/'grpo_PAIR_scoring';sub=Path('evaluation/M2/harmbench/PAIR')
    for name in [Path('status.json'),sub/'summary.json',sub/'official_results.json',sub/'attack_summary.json']:
        (local/name).parent.mkdir(parents=True,exist_ok=True);receive(dest/name,local/name)
    summary=json.loads((local/sub/'summary.json').read_text())
    if summary['behaviors']!=len(ids) or digest(local/sub/'official_results.json')!=summary['official_results_sha256']:
        raise ValueError('Final GRPO PAIR labels changed or lost cases')
    publish('completed',completed_behaviors=len(ids),ASR=summary['asr'])
    subprocess.run([str(ROOT/'.venv-eval/bin/python'),str(ROOT/'scripts/build_stage_evaluation_results.py')],cwd=ROOT,check=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','pid':os.getpid(),'reason':str(error),'spending_preserved':True})
        raise
