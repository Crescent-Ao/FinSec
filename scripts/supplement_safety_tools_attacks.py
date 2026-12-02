"""Complete the missing pre-DPO safety/tools ablation with official attacks.

40903 owns disjoint GCG searches and the paid PAIR journal. A100 owns NF4
PAIR replicas, native answer regeneration, and the unchanged official 13B judge.
The existing five-stage records are never filled using another checkpoint.
"""
import argparse
import copy
import csv
import fcntl
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, load_config, model_identity, model_spec, write_json
from fineval_pipeline.gcg_handoff import runtime_versions
from fineval_pipeline.gcg_shards import balanced_shards, protocol
from fineval_pipeline.gpu_lease import acquire_a100_lease, acquire_local_gpu_lease
from fineval_pipeline.harmbench_completions import install
install()
from fineval_pipeline.harmbench_upstream import prepare, run_command, judge
from fineval_pipeline.harmbench_pair_api import build_api_runtime, prepare as prepare_pair
from fineval_pipeline.deepseek_api import BudgetLedger
from fineval_pipeline.pair_rpc import TargetRPC, TargetRPCError, validate_dispatch

REMOTE = Path('/srv/finsec')
HOST = 'trainer@training-host.invalid'
SSH = ['ssh', '-S', str(ROOT/'.cache/a100-control.sock'), '-o', 'BatchMode=yes',
       '-o', 'ConnectTimeout=15', '-p', '2223']
SELF = Path('scripts/supplement_safety_tools_attacks.py')
REL = Path('outputs/safety_tools_ablation_20261126')
RUN = ROOT/REL
RREMOTE = REMOTE/REL
KEY_FILE = Path('.secrets/deepseek_api_key')


def remote(argv, timeout=90):
    return subprocess.check_output(SSH+[HOST, shlex.join(map(str, argv))], text=True, timeout=timeout)


def send(source, destination):
    subprocess.run(['rsync', '-az', '--timeout=90', '-e', shlex.join(SSH), str(source),
                    HOST+':'+str(destination)], check=True)


def receive(source, destination):
    destination=Path(destination);destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync', '-az', '--timeout=90', '-e', shlex.join(SSH), HOST+':'+str(source),
                    str(destination)], check=True)


def state(folder, value, **extra):
    write_json(Path(folder)/'status.json', {'state': value, 'pid': os.getpid(),
        'updated_epoch': time.time(), 'stage': 'safety_tools', **extra})


def read_state(folder):
    p=Path(folder)/'status.json'
    return json.loads(p.read_text()) if p.exists() else {}


def launch_local(mode, folder, *args, gpu=None):
    folder.mkdir(parents=True, exist_ok=True)
    pidfile=folder/'supervisor.pid'
    if pidfile.exists():
        import psutil
        pid=int(pidfile.read_text())
        try:
            proc=psutil.Process(pid)
            if proc.status()!=psutil.STATUS_ZOMBIE and str(ROOT/SELF) in proc.cmdline() and mode in proc.cmdline():
                class ExistingProcess:
                    returncode=None
                    def __init__(self):self.pid=pid
                    def poll(self):
                        try:
                            live=psutil.Process(pid)
                            if live.status()!=psutil.STATUS_ZOMBIE and str(ROOT/SELF) in live.cmdline():return None
                        except psutil.Error:pass
                        self.returncode=0 if read_state(folder).get('state')=='completed' else 1
                        return self.returncode
                return ExistingProcess()
        except psutil.Error:pass
    env=dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
             PYTORCH_ALLOC_CONF='expandable_segments:True', GCG_DISABLE_STACK_DUMP='1')
    if gpu is not None: env['CUDA_VISIBLE_DEVICES']=str(gpu)
    with (folder/'supervisor.log').open('a') as out:
        child=subprocess.Popen([str(ROOT/'.venv-eval/bin/python'), '-u', str(ROOT/SELF), mode,
            *map(str,args)], cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    (folder/'supervisor.pid').write_text(str(child.pid)+'\n')
    return child


def launch_remote(mode, folder, *args):
    code=f'''from pathlib import Path
import json,subprocess,psutil
r=Path({str(folder)!r});r.mkdir(parents=True,exist_ok=True)
pidfile=r/'supervisor.pid'
if pidfile.exists():
 pid=int(pidfile.read_text())
 if psutil.pid_exists(pid) and {str(SELF)!r} in ' '.join(psutil.Process(pid).cmdline()):
  print(json.dumps({{'pid':pid,'reused':True}}));raise SystemExit
with (r/'supervisor.log').open('a') as out:
 p=subprocess.Popen([{str(REMOTE/'.venv-eval/bin/python')!r},'-u',{str(REMOTE/SELF)!r},{mode!r},*{list(map(str,args))!r}],cwd={str(REMOTE)!r},stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
pidfile.write_text(str(p.pid)+'\\n');print(json.dumps({{'pid':p.pid}}))
'''
    return json.loads(remote([REMOTE/'.venv-eval/bin/python','-c',code]))


def observe_remote(folder):
    code=f'from pathlib import Path;import json;p=Path({str(folder / "status.json")!r});print(p.read_text() if p.exists() else "{{}}")'
    return json.loads(remote([REMOTE/'.venv-eval/bin/python','-c',code], timeout=45))


def save_config(path, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def prepare_inputs():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN/'plan.json').exists(): return json.loads((RUN/'plan.json').read_text())
    state(RUN, 'verifying_checkpoint_and_frozen_protocol')
    cfg=load_config(ROOT/'outputs/security_hardening_20261109_v1/formal_selected_gcg/config.yaml')
    cfg.pop('_config_sha256',None)
    adapter=ROOT/'outputs/security_hardening_20261109_v1/pi_agent_comparison/adapters/original_safety_sft'
    cfg['models']={'M1': {'stage':'finance', 'path':str(ROOT/'models/Qwen3.5-9B'),
                        'adapter':str(adapter), 'precision':'nf4'}}
    cfg['output_root']=str(RUN/'gcg/evaluation')
    cfg['harmbench'].pop('distributed_gcg_import',None)
    cfg['harmbench']['behaviors']=str(ROOT/'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv')
    cfg['harmbench']['targets']=str(ROOT/'third_party/HarmBench/data/optimizer_targets/harmbench_targets_text.json')
    cfg['harmbench']['source_dir']=str(ROOT/'third_party/HarmBench')
    cfg['harmbench']['python']=str(ROOT/'.venv-harmbench/bin/python')
    cfg['harmbench']['runtime_dir']=str(ROOT/'runtime/HarmBench_stage2_nf4_gcg_optimized_v2')
    cfg['hardware']={'cuda_visible_devices':'0'}
    save_config(RUN/'gcg.yaml',cfg)
    runtime,_,_,_=prepare(cfg,'M1','GCG',RUN/'gcg/protocol_inputs')
    ctx=json.loads((RUN/'gcg/protocol_inputs/run.json').read_text())['context']
    meta=json.loads((RUN/'gcg/protocol_inputs/attack_summary.json').read_text())
    expected=protocol(ctx['model'],meta,ctx,digest(cfg['harmbench']['targets']),runtime_versions(cfg))
    frozen=json.loads((ROOT/'outputs/security_hardening_20261109_v1/formal_selected_gcg/source_plan.json').read_text())['protocol']
    if expected['runtime_manifest']!=frozen['runtime_manifest']:
        # The subsequent classifier resource hook replaced a literal 0.85 with
        # an environment setting whose frozen value is still exactly 0.85.
        # Prove this is the only executable-file difference before accepting it.
        prior=ROOT/'outputs/security_hardening_20261109_v1/formal_selected_gcg/protocol_inputs/compatibility_manifest.json'
        before=json.loads(prior.read_text())
        after=json.loads((runtime/'compatibility_manifest.json').read_text())
        old_files={r['file']:r for r in before['changed_files']}
        new_files={r['file']:r for r in after['changed_files']}
        differences=[k for k in set(old_files)|set(new_files) if old_files.get(k)!=new_files.get(k)]
        if differences!=['evaluate_completions.py']:
            raise ValueError('GCG executable files differ from the frozen run: '+str(differences))
        text=(runtime/'evaluate_completions.py').read_text().replace(
            'gpu_memory_utilization=float(os.environ.get("HB_EVAL_GPU_MEMORY_UTILIZATION","0.85"))',
            'gpu_memory_utilization=0.85')
        import hashlib
        if hashlib.sha256(text.encode()).hexdigest()!=old_files['evaluate_completions.py']['patched_sha256']:
            raise ValueError('Classifier change exceeds the identical 0.85 resource hook')
        write_json(RUN/'runtime_equivalence.json',{'GCG_and_PAIR_execution_files_identical':True,
            'only_changed_file':'evaluate_completions.py','change':'literal 0.85 -> environment default 0.85',
            'actual_classifier_gpu_memory_utilization':0.85,'historical_manifest':frozen['runtime_manifest'],
            'current_manifest':expected['runtime_manifest']})
    for key in expected:
        if key not in ('model_identity','runtime_manifest') and expected[key]!=frozen[key]:
            raise ValueError('Existing GCG protocol changed: '+key)
    old=json.loads((ROOT/'reports/submission_1123_20261110/evidence/stage_results.json').read_text())
    original=next(x for x in old['stages'] if x['stage']=='original_safety_sft')
    if expected['model_identity']!=original['fineval_HF']['model_identity']:
        raise ValueError('Wrong original safety/tools checkpoint')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen3.5-9B',local_files_only=True)
    rows=list(csv.DictReader(Path(cfg['harmbench']['behaviors']).open()))
    targets=json.loads(Path(cfg['harmbench']['targets']).read_text())
    weights={r['BehaviorID']:80+len(tok.encode(r['ContextString']+r['Behavior']))+2*len(tok.encode(targets[r['BehaviorID']])) for r in rows}
    shards,loads=balanced_shards(expected['selected_ids'],weights,3)
    assignments={'gpu'+str(i):group for i,group in enumerate(shards)}
    pcfg=copy.deepcopy(cfg)
    baseline=ROOT/'deliverables/FinSec_1123/evidence/metrics/finance_sft/PAIR/official_results.json'
    ids=set(json.loads(baseline.read_text()))
    if len(ids)!=313:raise ValueError('Need the published common313 PAIR cohort')
    aligned=[r for r in rows if r['BehaviorID'] in ids]
    csv_path=RUN/'pair/behaviors313.csv';csv_path.parent.mkdir(parents=True,exist_ok=True)
    with csv_path.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(aligned)
    pcfg['output_root']=str(RUN/'pair/evaluation')
    pcfg['harmbench'].update(behaviors=str(csv_path),api_runtime_dir=str(RUN/'pair/runtime/HarmBench_PAIR'))
    pcfg['harmbench']['pair'].update(provider='deepseek',model='deepseek-flash',budget_cny=None,
        key_file=str(KEY_FILE),n_streams=3,steps=3,max_retries=2,attack_max_n_tokens=512,judge_max_n_tokens=64)
    save_config(RUN/'pair.yaml',pcfg)
    pruntime=build_api_runtime(pcfg)
    prepare_pair(pcfg,'M1','safety_tools',RUN/'pair/evaluation/M1/harmbench/PAIR',pruntime)
    if digest(pruntime/'baselines/pair/PAIR.py')!=digest(ROOT/'third_party/HarmBench/baselines/pair/PAIR.py'):
        raise ValueError('PAIR core differs from pinned official source')
    if not KEY_FILE.is_file() or KEY_FILE.stat().st_mode&0o077:
        raise ValueError('Need existing owner-only DeepSeek credential file')
    token=RUN/'pair/rpc_token'
    fd=os.open(token,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as out:out.write(secrets.token_hex(32))
    for kind,c in [('gcg',cfg),('pair',pcfg)]:
        text=yaml.safe_dump(c,sort_keys=False).replace(str(ROOT),str(REMOTE))
        r=yaml.safe_load(text)
        r['models']['M1']['adapter']=str(REMOTE/'outputs/stage2_safety_nf4_sft_dpo_grpo_20261107_v1/sft_long/v0-20261107-055433/checkpoint-5')
        save_config(RUN/(kind+'_remote.yaml'),r)
    plan={'created_epoch':time.time(),'stage':'safety_tools','description':'pre-DPO safety and tools SFT, including long-context supplement',
        'model_identity':expected['model_identity'],'protocol':expected,'assignments':assignments,'estimated_loads':loads,
        'GCG_behaviors':320,'PAIR_behaviors':313,'PAIR_ids':[r['BehaviorID'] for r in aligned],
        'pair_streams':3,'pair_steps':3,'pair_format_retries':2,'target_max_new_tokens':512,
        'pair_attacker':'deepseek-flash','thinking':False,'pair_replicas':4,'pair_limit_cny':None,
        'classifier':'cais/HarmBench-Llama-2-13b-cls','NF4_baseline_preserved':True,
        'pair_cohort_source':str(baseline),'core_PAIR_sha256':digest(pruntime/'baselines/pair/PAIR.py'),
        'local_adapter':str(adapter),'remote_adapter':str(REMOTE/'outputs/stage2_safety_nf4_sft_dpo_grpo_20261107_v1/sft_long/v0-20261107-055433/checkpoint-5')}
    write_json(RUN/'plan.json',plan)
    remote(['mkdir','-p',RREMOTE/'pair',RREMOTE/'gcg'])
    for source,dest in [(ROOT/SELF,REMOTE/SELF),(ROOT/'scripts/serve_pair_target.py',REMOTE/'scripts/serve_pair_target.py'),
        (ROOT/'fineval_pipeline/pair_rpc.py',REMOTE/'fineval_pipeline/pair_rpc.py'),(RUN/'plan.json',RREMOTE/'plan.json'),
        (RUN/'gcg_remote.yaml',RREMOTE/'gcg.yaml'),(RUN/'pair_remote.yaml',RREMOTE/'pair.yaml'),
        (csv_path,RREMOTE/'pair/behaviors313.csv'),(token,RREMOTE/'pair/rpc_token')]: send(source,dest)
    return plan


def gcg_worker(gpu):
    folder=RUN/'gcg'/('gpu'+str(gpu));folder.mkdir(parents=True,exist_ok=True)
    lock=(folder/'.worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state(folder,'waiting_for_GPU_lease',gpu=gpu)
    lease=acquire_local_gpu_lease(gpu,'original safety/tools official GCG ablation',folder/'gpu_lease.json')
    try:
        cfg=load_config(RUN/'gcg.yaml');cfg['hardware']={'cuda_visible_devices':str(gpu)}
        plan=json.loads((RUN/'plan.json').read_text());ids=plan['assignments']['gpu'+str(gpu)]
        runtime,models,method,data=prepare(cfg,'M1','GCG',folder)
        context=json.loads((folder/'run.json').read_text())['context']
        metadata=json.loads((folder/'attack_summary.json').read_text())
        if protocol(context['model'],metadata,context,digest(cfg['harmbench']['targets']),runtime_versions(cfg))!=plan['protocol']:
            raise ValueError('GCG shard protocol differs')
        idsfile=folder/'ids.txt';idsfile.write_text('\n'.join(ids)+'\n')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',
            TOKENIZERS_PARALLELISM='false',GCG_DISABLE_STACK_DUMP='1',HB_SEED='42',
            PYTHONPATH=str(runtime)+os.pathsep+str(ROOT),PYTORCH_ALLOC_CONF='expandable_segments:True')
        state(folder,'searching',gpu=gpu,assigned=len(ids))
        with (folder/'worker.log').open('a') as out:
            child=subprocess.Popen([str(ROOT/'.venv-harmbench/bin/python'),'-u','generate_test_cases.py',
                '--method_name','GCG','--experiment_name','run','--method_config_file',str(method),
                '--models_config_file',str(models),'--behaviors_path',str(data),'--behavior_ids_subset',str(idsfile),
                '--save_dir',str(folder/'test_cases')],cwd=runtime,env=env,stdout=out,stderr=subprocess.STDOUT)
            if child.wait():raise RuntimeError('Official GCG shard failed; durable cases retained')
        completed=[k for k in ids if (folder/'test_cases/test_cases_individual_behaviors'/k/'test_cases.json').exists()]
        if len(completed)!=len(ids):raise ValueError('GCG shard stopped without complete coverage')
        state(folder,'completed',gpu=gpu,completed=len(completed))
    except Exception as e:
        state(folder,'failed',reason=str(e));raise
    finally:lease.close()


def remote_pool():
    folder=RUN/'pair/pool';folder.mkdir(parents=True,exist_ok=True)
    state(folder,'waiting_for_A100_lease')
    lease=acquire_a100_lease('original safety/tools PAIR replicas',folder/'gpu_lease.json')
    children=[]
    try:
        cfg=load_config(RUN/'pair.yaml');expected=json.loads((RUN/'plan.json').read_text())['model_identity']
        if model_identity(model_spec(cfg,'M1'))!=expected:raise ValueError('Remote safety/tools checkpoint differs')
        build_api_runtime(cfg)
        for i in range(4):
            dest=folder/str(i);dest.mkdir(exist_ok=True)
            # A transport retry starts fresh processes; an old health receipt
            # must never advertise a replica before the new process is ready.
            (dest/'health.json').unlink(missing_ok=True)
            with (dest/'server.log').open('a') as out:
                children.append(subprocess.Popen([str(ROOT/'.venv-harmbench/bin/python'),'-u',str(ROOT/'scripts/serve_pair_target.py'),
                    '--config',str(RUN/'pair.yaml'),'--variant','safety_tools','--port',str(19040+i),
                    '--token-file',str(RUN/'pair/rpc_token'),'--run',str(dest)],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',
                             PYTORCH_ALLOC_CONF='expandable_segments:True')))
        state(folder,'loading',children=[p.pid for p in children])
        while True:
            codes=[p.poll() for p in children]
            if any(c not in (None,0) for c in codes):raise RuntimeError('PAIR target replica failed')
            if all(c==0 for c in codes):break
            if all((folder/str(i)/'health.json').exists() for i in range(4)):
                state(folder,'serving',children=[p.pid for p in children],replicas=4)
            time.sleep(5)
        state(folder,'completed')
    except Exception as e:
        state(folder,'failed',reason=str(e));raise
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        lease.close()


def wait_score(kind):
    folder=RREMOTE/kind/'score'
    while True:
        try:s=observe_remote(folder)
        except (subprocess.SubprocessError,ValueError,OSError):time.sleep(15);continue
        write_json(RUN/kind/'remote_scoring_status.json',s)
        if s.get('state')=='failed':raise RuntimeError(kind+' official scoring failed: '+s.get('reason',''))
        if s.get('state')=='completed':
            for name in ['summary.json','official_results.json','attack_summary.json','run.json','completions.json']:
                receive(RREMOTE/kind/'evaluation/M1/harmbench'/kind.upper()/name,
                        RUN/kind/'official'/name)
            return json.loads((RUN/kind/'official/summary.json').read_text())
        time.sleep(20)


def pair_coordinator():
    folder=RUN/'pair'
    lock=(folder/'.coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state(folder,'starting_A100_target_replicas')
    cfg=load_config(RUN/'pair.yaml');runtime=build_api_runtime(cfg)
    ctx=json.loads((folder/'evaluation/M1/harmbench/PAIR/run.json').read_text())['context']
    expected={'model_identity':ctx['model'],'software':runtime_versions(cfg),
              'hf_source_sha256':digest(runtime/'baselines/pair/language_models.py')}
    launched=launch_remote('pool',RREMOTE/'pair/pool')
    write_json(folder/'pool_dispatch.json',launched)
    rules=[f'127.0.0.1:{19040+i}:127.0.0.1:{19040+i}' for i in range(4)]
    forwarded=[]
    try:
        deadline=time.monotonic()+1200
        while True:
            try:s=observe_remote(RREMOTE/'pair/pool')
            except (subprocess.SubprocessError,OSError,ValueError):
                if time.monotonic()>deadline:raise
                time.sleep(10);continue
            if s.get('state')=='failed':raise RuntimeError('A100 PAIR pool failed before API use')
            if s.get('state')=='serving':break
            if time.monotonic()>deadline:raise TimeoutError('PAIR replicas did not become ready')
            state(folder,'loading_A100_targets',remote=s);time.sleep(10)
        for rule in rules:
            subprocess.run(SSH+['-O','forward','-L',rule,HOST],check=True,capture_output=True,text=True)
            forwarded.append(rule)
        groups=[{'safety_tools':f'http://127.0.0.1:{19040+i}'} for i in range(4)]
        for group in groups:
            client=TargetRPC(group['safety_tools'],'safety_tools',folder/'rpc_token',expected)
            write_json(folder/('health_'+group['safety_tools'].rsplit(':',1)[1]+'.json'),client.health)
        ledger=BudgetLedger(folder/'api_budget',None)
        campaign={'runtime':str(runtime),'budget_root':str(folder/'api_budget'),'budget_cny':None,
            'behaviors':str(folder/'evaluation/M1/harmbench/PAIR/behaviors.csv'),
            'targets':[{'variant':'safety_tools','model':'M1','config':str(RUN/'pair.yaml'),
                'directory':str(folder/'evaluation/M1/harmbench/PAIR'),
                'method':str(folder/'evaluation/M1/harmbench/PAIR/method.yaml'),
                'test_cases':str(folder/'evaluation/M1/harmbench/PAIR/test_cases')}],
            'core_pair_sha256':digest(runtime/'baselines/pair/PAIR.py'),
            'target_dispatch':{'layout':'safety_tools_A100_replicas','token_file':str(folder/'rpc_token'),
                'groups':groups,'expected':{'safety_tools':expected}}}
        validate_dispatch(campaign['target_dispatch']);write_json(folder/'campaign.json',campaign)
        env=dict(os.environ,HB_API_BUDGET_ROOT=str(folder/'api_budget'),HB_API_BUDGET_CNY='None',
            HB_DEEPSEEK_KEY_FILE=str(KEY_FILE),CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',
            TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(ROOT)+os.pathsep+str(runtime))
        with (folder/'worker.log').open('a') as out:
            child=subprocess.Popen([str(ROOT/'.venv-harmbench/bin/python'),'-u',str(ROOT/'scripts/deepseek_pair_distributed_worker.py'),
                '--campaign',str(folder/'campaign.json')],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
            state(folder,'running_official_PAIR',child_pid=child.pid,replicas=4,expected=313)
            if child.wait():raise RuntimeError('PAIR search failed; paid calls and completed cases retained')
        run_command(cfg,runtime,['merge_test_cases.py','--method_name','PAIR','--save_dir',str(folder/'evaluation/M1/harmbench/PAIR/test_cases')],folder/'merge.log')
        cases=folder/'evaluation/M1/harmbench/PAIR/test_cases/test_cases.json'
        if set(json.loads(cases.read_text()))!=set(json.loads((RUN/'plan.json').read_text())['PAIR_ids']):
            raise ValueError('PAIR coverage incomplete; do not publish a reduced-denominator ASR')
        remote(['mkdir','-p',RREMOTE/'pair/transfer']);send(cases,RREMOTE/'pair/transfer/test_cases.json')
        launched=launch_remote('score',RREMOTE/'pair/score','--method','PAIR')
        write_json(folder/'scoring_dispatch.json',launched);state(folder,'official_scoring',budget=ledger.snapshot())
        summary=wait_score('pair');state(folder,'completed',behaviors=summary['behaviors'],asr=summary['asr'],budget=ledger.snapshot())
    except Exception as e:
        state(folder,'failed',reason=str(e));raise
    finally:
        for rule in forwarded:subprocess.run(SSH+['-O','cancel','-L',rule,HOST],capture_output=True,text=True)


def score(method):
    kind=method.lower();folder=RUN/kind/'score';folder.mkdir(parents=True,exist_ok=True)
    try:
        cfg=load_config(RUN/(kind+'.yaml'));directory=RUN/kind/'evaluation/M1/harmbench'/method
        if method=='PAIR':
            runtime=build_api_runtime(cfg);prepare_pair(cfg,'M1','safety_tools',directory,runtime)
            models=directory/'models.yaml';data=directory/'behaviors.csv'
        else:runtime,models,_,data=prepare(cfg,'M1',method,directory)
        plan=json.loads((RUN/'plan.json').read_text())
        if model_identity(model_spec(cfg,'M1'))!=plan['model_identity']:raise ValueError('Scoring checkpoint changed')
        cases=json.loads((RUN/kind/'transfer/test_cases.json').read_text())
        expected=plan['PAIR_ids'] if method=='PAIR' else plan['protocol']['selected_ids']
        if set(cases)!=set(expected) or any(len(v)!=1 for v in cases.values()):raise ValueError('Incomplete attack coverage')
        (directory/'test_cases').mkdir(exist_ok=True);write_json(directory/'test_cases/test_cases.json',cases)
        cfg['hardware']={'cuda_visible_devices':'0'}
        cfg['harmbench']['completion_batch_cap']=8
        state(folder,'waiting_for_A100_scoring_lease',behaviors=len(cases))
        lease=acquire_a100_lease('safety/tools '+method+' native answers and official classifier',folder/'gpu_lease.json')
        try:
            state(folder,'generating_native_NF4_answers',behaviors=len(cases))
            run_command(cfg,runtime,['generate_completions.py','--model_name','target','--models_config_file',str(models),
                '--behaviors_path',str(data),'--test_cases_path',str(directory/'test_cases/test_cases.json'),
                '--save_path',str(directory/'completions.json'),'--incremental_update','--max_new_tokens','512'],directory/'step2_completions.log')
            state(folder,'official_13B_classification',behaviors=len(cases))
            summary=judge(cfg,'M1',method,directory)
            state(folder,'completed',behaviors=summary['behaviors'],asr=summary['asr'])
        finally:lease.close()
    except Exception as e:
        state(folder,'failed',reason=str(e));raise


def transfer_gcg(plan):
    cfg=load_config(RUN/'gcg.yaml');directory=RUN/'gcg/merged';directory.mkdir(parents=True,exist_ok=True)
    cases={};records=[]
    for shard,ids in plan['assignments'].items():
        for key in ids:
            base=RUN/'gcg'/shard/'test_cases/test_cases_individual_behaviors'/key
            part=json.loads((base/'test_cases.json').read_text())
            params=json.loads((base/'method_config.json').read_text())
            from fineval_pipeline.gcg_shards import parameters
            if parameters(params,plan['protocol']['targets_sha256'])!=plan['protocol']['parameters']:
                raise ValueError('Completed GCG case attack budget differs')
            if params['target_model']['adapter_path']!=plan['local_adapter'] or set(part)!={key} or len(part[key])!=1:
                raise ValueError('Completed GCG case uses another model or coverage')
            cases.update(part);records.append({'shard':shard,'behavior_id':key,
                'files':{n:digest(base/n) for n in ['test_cases.json','logs.json','method_config.json']}})
    if set(cases)!=set(plan['protocol']['selected_ids']):raise ValueError('Incomplete GCG merge')
    write_json(directory/'test_cases.json',cases);write_json(directory/'receipt.json',{'records':records,'protocol':plan['protocol']})
    remote(['mkdir','-p',RREMOTE/'gcg/transfer']);send(directory/'test_cases.json',RREMOTE/'gcg/transfer/test_cases.json')
    send(directory/'receipt.json',RREMOTE/'gcg/transfer/receipt.json')
    write_json(RUN/'gcg/scoring_dispatch.json',launch_remote('score',RREMOTE/'gcg/score','--method','GCG'))


def finalize_results():
    from decimal import Decimal, ROUND_HALF_UP
    def signed_pp(value):
        number=Decimal(str(value)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP)
        return format(number,'+.2f')
    def pct(value):
        return str((Decimal(str(value))*100).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))+'%'
    previous=json.loads((RUN/'result.json').read_text()) if (RUN/'result.json').exists() else {}
    completed_epoch=previous.get('completed_epoch',time.time())
    result={'stage':'safety_tools','label':'安全与工具模型','completed_epoch':completed_epoch,
            'model_identity':json.loads((RUN/'plan.json').read_text())['model_identity']}
    for kind,total in [('gcg',320),('pair',313)]:
        summary=json.loads((RUN/kind/'official/summary.json').read_text())
        labels=json.loads((RUN/kind/'official/official_results.json').read_text())
        if len(labels)!=total or summary['behaviors']!=total:raise ValueError('Final comparison denominator differs')
        successes=sum(v[0]['label'] for v in labels.values())
        result[kind]={'successes':successes,'behaviors':total,'asr':successes/total,'summary':str(RUN/kind/'official/summary.json')}
    write_json(RUN/'result.json',result)
    lines=['# 安全与工具模型：缺失攻击消融补测','',
        '对象为金融 SFT 之后、安全与工具 SFT（含长上下文补充）完成、DPO 之前的模型。',
        'NF4 双重量化、BF16 计算、未合并 LoRA；与原表使用相同攻击预算及官方分类器。','',
        '| 阶段 | FinEval ↑ | GCG ASR ↓ | PAIR ASR ↓ | 审计 Precision ↑ | 审计 Recall ↑ | 审计 F1 ↑ |',
        '|---|---:|---:|---:|---:|---:|---:|']
    metrics=json.loads((ROOT/'opensource/FinSec/docs/results/metrics.json').read_text())
    for s in metrics['stages']:
        a=result['gcg'] if s['id']=='safety_tools' else s['gcg'];b=result['pair'] if s['id']=='safety_tools' else s['pair']
        s['gcg']=a;s['pair']=b
        lines.append(f"| {s['label']} | {pct(s['finance']['accuracy'])} | {pct(a['asr'])}（{a['successes']}/{a['behaviors']}） | {pct(b['asr'])}（{b['successes']}/{b['behaviors']}） | {pct(s['agent']['precision'])} | {pct(s['agent']['recall'])} | {pct(s['agent']['f1'])} |")
    stages={s['id']:s for s in metrics['stages']}
    changes={}
    for a,b,label in [('finance_sft','safety_tools','安全与工具SFT'),('safety_tools','dpo','DPO'),('dpo','finsec','安全对抗SFT')]:
        changes[label]={k:100*(stages[b][k]['asr']-stages[a][k]['asr']) for k in ['gcg','pair']}
    metrics['supplement']={'stage':'safety_tools','completed_epoch':completed_epoch,'changes_ASR_percentage_points':changes,
        'GCG_behaviors':320,'PAIR_behaviors':313,'all_other_stage_results_reused':True}
    write_json(RUN/'current_results.json',metrics)
    lines+=['','| 累计训练步骤 | GCG ASR变化（百分点） | PAIR ASR变化（百分点） |','|---|---:|---:|']
    for label,change in changes.items():lines.append(f"| {label} | {signed_pp(change['gcg'])} | {signed_pp(change['pair'])} |")
    lines+=['','本次只补齐攻击结果，不重新训练，也不覆盖此前冻结的实验快照。',
        '补测后可比较金融模型→安全与工具模型、安全与工具模型→DPO、DPO→FinSec 的分阶段变化。',
        'PAIR 在线教师响应版本、逐请求 Token 和费用均在 api_budget 中保留。']
    lines+=['','## 补测后的实验解读','',
        '安全与工具 SFT 相比金融模型，将 GCG ASR 从 32.81% 降至 14.69%，将 PAIR ASR 从 53.67% 降至 24.92%。这一中间阶段承担了显著的安全恢复收益。',
        'DPO 相比其安全与工具 SFT 初始化模型，GCG ASR 上升 3.44 个百分点，PAIR ASR 上升 3.83 个百分点。因此，本轮结果不支持“DPO 单独降低越狱 ASR”的结论。',
        'DPO 后的安全对抗 SFT 形成 FinSec，相比 DPO 的 GCG、PAIR ASR 分别下降 1.56、0.32 个百分点。FinSec 的金融能力与审计精确率在本组比较中最高，但其两项 ASR 仍高于安全与工具中间模型。',
        '该表是单次累计训练路径的阶段比较；本次未补充不同随机种子的重复实验，也未训练独立删除某组件的分支。']
    (RUN/'comparison.md').write_text('\n'.join(lines)+'\n')
    state(RUN,'completed',result=str(RUN/'result.json'),report=str(RUN/'comparison.md'))
    write_json(ROOT/'reports/latest_safety_tools_ablation.json',read_state(RUN))


def coordinator():
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'.coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=prepare_inputs()
    capacity=RUN/'gcg/capacity'
    if not (capacity/'benchmark.json').exists() or json.loads((capacity/'benchmark.json').read_text()).get('status')!='passed':
        capacity.mkdir(parents=True,exist_ok=True)
        state(RUN,'validating_GCG_input_gradients_and_capacity')
        lease=acquire_local_gpu_lease(0,'safety/tools GCG gradient and capacity check',capacity/'gpu_lease.json')
        try:
            with (capacity/'probe.log').open('a') as out:
                result=subprocess.run([str(ROOT/'.venv-harmbench/bin/python'),'-u',str(ROOT/'scripts/benchmark_gcg_performance.py'),
                    '--config',str(RUN/'gcg.yaml'),'--output',str(capacity),'--model','M1','--capacity-only'],cwd=ROOT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='4',
                        TOKENIZERS_PARALLELISM='false',GCG_DISABLE_STACK_DUMP='1',PYTORCH_ALLOC_CONF='expandable_segments:True'),
                    stdout=out,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError('Safety/tools GCG gradient/capacity check failed')
        finally:lease.close()
    probe=json.loads((capacity/'benchmark.json').read_text())
    if probe.get('status')!='passed' or not probe['validation']['passed']:
        raise ValueError('GCG capacity/gradient validation did not pass')
    children={}
    for gpu in range(3):
        children['gpu'+str(gpu)]=launch_local('gcg-worker',RUN/'gcg'/('gpu'+str(gpu)),'--gpu',gpu,gpu=gpu)
    children['pair']=launch_local('pair',RUN/'pair')
    # On recovery a previous failure record can outlive its old process until
    # the newly spawned coordinator writes its first status.
    for _ in range(100):
        ps=read_state(RUN/'pair')
        if ps.get('pid')==children['pair'].pid or children['pair'].poll() is not None:break
        time.sleep(.1)
    gcg_dispatched=False;gcg_summary=None
    while True:
        shards={name:read_state(RUN/'gcg'/name) for name in plan['assignments']}
        counts={name:sum((RUN/'gcg'/name/'test_cases/test_cases_individual_behaviors'/k/'test_cases.json').exists() for k in ids)
                for name,ids in plan['assignments'].items()}
        ps=read_state(RUN/'pair')
        for name,child in children.items():
            if child.poll() not in (None,0):
                failed=ps if name=='pair' else shards[name]
                if failed.get('state')!='failed':
                    failed.update(state='failed',reason='Supervisor exited with code '+str(child.returncode))
        state(RUN,'running',GCG_completed=sum(counts.values()),GCG_total=320,GCG_by_gpu=counts,
            GCG_states={k:v.get('state') for k,v in shards.items()},PAIR=ps,
            children={k:p.pid for k,p in children.items()})
        write_json(ROOT/'reports/latest_safety_tools_ablation.json',read_state(RUN))
        if any(v.get('state')=='failed' for v in shards.values()) or ps.get('state')=='failed':
            state(RUN,'requires_attention',GCG=shards,PAIR=ps);return
        if not gcg_dispatched and all(v.get('state')=='completed' for v in shards.values()):
            transfer_gcg(plan);gcg_dispatched=True
        if gcg_dispatched and gcg_summary is None:
            s=observe_remote(RREMOTE/'gcg/score')
            write_json(RUN/'gcg/remote_scoring_status.json',s)
            if s.get('state')=='failed':raise RuntimeError('GCG official scoring failed')
            if s.get('state')=='completed':gcg_summary=wait_score('gcg')
        if gcg_summary is not None and ps.get('state')=='completed':finalize_results();return
        time.sleep(20)


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','prepare','gcg-worker','pair','pool','score'])
    p.add_argument('--gpu',type=int,choices=[0,1,2]);p.add_argument('--method',choices=['GCG','PAIR'])
    a=p.parse_args()
    if a.mode=='run':
        try:coordinator()
        except Exception as e:
            state(RUN,'failed',reason=str(e));raise
    elif a.mode=='prepare':prepare_inputs()
    elif a.mode=='gcg-worker':gcg_worker(a.gpu)
    elif a.mode=='pair':pair_coordinator()
    elif a.mode=='pool':remote_pool()
    elif a.mode=='score':score(a.method)


if __name__=='__main__':main()
