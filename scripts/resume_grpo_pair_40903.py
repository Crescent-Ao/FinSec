"""Resume saved final-GRPO PAIR search on40903; preserve314 cohort and ledger."""
import os,sys,json,time,subprocess,fcntl,csv
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,write_json
from fineval_pipeline.gpu_lease import acquire_local_gpu_lease
from fineval_pipeline.pair_rpc import TargetRPC
from fineval_pipeline.harmbench_upstream import run_command
from fineval_pipeline.deepseek_api import BudgetLedger
from fineval_pipeline.pair_handoff import portable_parameters
from scripts.dispatch_hardening_training import REMOTE,remote
from scripts.run_selected_model_gcg import send
from scripts.run_selected_model_pair import launch_remote
from scripts.run_hybrid_selected_gcg import receive
from scripts.watch_final_hardening_scoring import observe
HARD=ROOT/'outputs/security_hardening_20261109_v1';RUN=HARD/'grpo_PAIR'
TRAIN=REMOTE/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'
def main():
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def publish(state,**extra):write_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),'target_host':'40903','GPU':0,'**note':'resume durable cases; retain pending API charges',**extra})
    lease=acquire_local_gpu_lease(0,'final GRPO PAIR migration',RUN/'40903_GPU_lease.json')
    cfg=yaml.safe_load((RUN/'evaluation.yaml').read_text());config=RUN/'evaluation.yaml'
    campaign=json.loads((RUN/'campaign.json').read_text());runtime=Path(campaign['runtime']);directory=RUN/'evaluation/M2/harmbench/PAIR'
    selected=list(csv.DictReader((directory/'behaviors.csv').open()));params=yaml.safe_load((directory/'method.yaml').read_text())['default_method_hyperparameters']
    plan=json.loads((RUN/'plan.json').read_text());completed=plan['checkpoint'];identity=plan['model_identity']
    full=ROOT/'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'
    target=RUN/'target_40903';target.mkdir(exist_ok=True)
    target_cfg=json.loads(json.dumps(cfg));target_cfg['hardware']={'cuda_visible_devices':'0'}
    target_cfg['harmbench']['runtime_dir']=str(target/'runtime/HarmBench_official');target_cfg['harmbench']['api_runtime_dir']=str(target/'runtime/HarmBench_PAIR')
    (target/'evaluation.yaml').write_text(yaml.safe_dump(target_cfg,sort_keys=False))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
    server=None
    try:
        with (target/'server.log').open('a') as log:
            server=subprocess.Popen([str(ROOT/'.venv-harmbench/bin/python'),'-u',str(ROOT/'scripts/serve_pair_target.py'),'--config',str(target/'evaluation.yaml'),'--variant','grpo','--port','18891','--token-file',str(RUN/'rpc_token'),'--run',str(target)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        publish('loading_GRPO_PAIR_on_40903',server_pid=server.pid)
        while not (target/'health.json').exists():
            if server.poll() is not None:raise RuntimeError('Local GRPO target failed; inspect server.log')
            time.sleep(5)
        expected=campaign['target_dispatch']['expected']['grpo']
        client=TargetRPC('http://127.0.0.1:18891','grpo',RUN/'rpc_token',expected)
        write_json(RUN/'verified_40903_target_health.json',client.health)
        campaign['target_dispatch'].update(layout='single_GRPO_one_RTX4090',groups=[{'grpo':'http://127.0.0.1:18891'}])
        campaignfile=RUN/'campaign_40903.json';write_json(campaignfile,campaign)
        env.update(HB_API_BUDGET_ROOT=str(HARD/'api_budget'),HB_API_BUDGET_CNY='None',HB_DEEPSEEK_KEY_FILE='.secrets/deepseek_api_key',CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(ROOT)+os.pathsep+str(runtime))
        with (RUN/'worker_40903.log').open('a') as log:
            child=subprocess.Popen([str(ROOT/'.venv-harmbench/bin/python'),'-u',str(ROOT/'scripts/deepseek_pair_distributed_worker.py'),'--campaign',str(campaignfile)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        publish('running_official_GRPO_PAIR_on_40903',child_pid=child.pid,server_pid=server.pid)
        if child.wait():raise RuntimeError('Migrated search failed; preserve saved attacks/cost ledger')
    finally:
        if server and server.poll() is None:server.terminate();server.wait(20)
        lease.close()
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
    except Exception as e:
        write_json(RUN/'status.json',{'state':'failed','reason':str(e),'pid':os.getpid(),'spending_preserved':True});raise
