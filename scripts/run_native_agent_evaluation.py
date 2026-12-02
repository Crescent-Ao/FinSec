"""Queue full-tool Agent evaluation as a separate protocol, without mixing v3 scores."""
import fcntl
import concurrent.futures
import psutil
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,write_json
from fineval_pipeline.gpu_lease import try_acquire_local_gpu_lease

HARD=ROOT/'outputs/security_hardening_20261109_v1'
SOURCE=HARD/'agent_restart_20261109_v3'
RUN=HARD/'agent_native_20261109_v5'
STAGES=['grpo_completed','selected_safety_sft41','dpo557','original_safety_sft','finance_sft','raw_nf4']


def main():
    RUN.mkdir(exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def publish(state,**extra):write_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),'external_model_calls':0,**extra})
    write_json(RUN/'plan.json',{'authorization':'User requested code execution and the fullest toolset with higher permissions',
        'stages':STAGES,'cases':82,'modes':['model','pi'],'max_model_calls_each_mode':12,'tokens_per_call':1024,
        'tools':['read_source','static_scan','search_code','lookup_rules','run_python_test','workspace_info','list_files','read_file','write_file','replace_text','run_command'],
        'permissions':'Per-case read/write persistent workspace and shell/Python execution; no host data/model/credential/GPU mounts or network',
        'source_files':{n:digest(ROOT/'pi_crypto_agent'/n) for n in ['agent_native.mjs','evaluate_native.mjs','native_worker_tools.py','sandbox.py','workspace_tools.py']},
        'native_tool_schema':True,'assistant_tool_calls_preserved':True,'tool_result_role':'tool','parsing':'Qwen3.5 native XML; legacyJSON fallback','separate_from_v3':True,'separate_from_v4':True,'shell_wall_seconds':30,'CPU_seconds':10,'memory_MiB':768,
        'limitations':'Current execution covers Python and available system tools; missing dependencies are reported; no host installation or fabrication of successful tests'})
    hf=json.loads((HARD/'fineval_HF_primary/comparison.json').read_text())
    adapters={'finance_sft':ROOT/'outputs/merged_full_ddp3_20261106T015850Z/training/v0-20261106-100608/checkpoint-22802',
        'original_safety_sft':HARD/'pi_agent_comparison/adapters/original_safety_sft',
        'dpo557':ROOT/'outputs/a100_dpo_checkpoint557','selected_safety_sft41':HARD/'phase3_corrected_ingestion/adapter',
        'grpo_completed':HARD/'fineval_HF_primary/adapters/grpo_completed'}
    assignment={'grpo_completed':1,'selected_safety_sft41':0,'dpo557':2,'original_safety_sft':1,'finance_sft':0,'raw_nf4':2}
    def acquire(stage,directory):
        gpu=assignment[stage]
        while True:
            handle=try_acquire_local_gpu_lease(gpu,'native tools v5 '+stage,directory/'GPU_lease.json')
            if handle is not None:
                free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                if free>=11*1024:return handle,gpu
                handle.close()
            permit=False
            if gpu in [0,2]:
                pair=HARD/'formal_pair_supplement_20261109'
                state=json.loads((pair/'status.json').read_text())
                permit=state.get('state')=='running_official_PAIR_search'
                for pid in state.get('server_pids',[]):
                    try:
                        proc=psutil.Process(pid);permit=permit and 'serve_pair_target.py' in ' '.join(proc.cmdline()) and str(pair) in ' '.join(proc.cmdline())
                    except psutil.NoSuchProcess:permit=False
            elif stage=='original_safety_sft':
                f=RUN/'grpo_completed/dispatch.json'
                if f.exists():
                    d=json.loads(f.read_text())
                    try:proc=psutil.Process(d['pid']);permit=proc.status()!=psutil.STATUS_ZOMBIE and str(RUN/'grpo_completed') in ' '.join(proc.cmdline())
                    except psutil.NoSuchProcess:pass
            if permit:
                slot=(ROOT/'.cache'/f'native_tools_v5_supplement_GPU{gpu}.lock').open('a')
                try:
                    fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                    if free>=11*1024:
                        write_json(directory/'GPU_lease.json',{'state':'authorized_colocation','GPU':gpu,'free_MiB':free,'other_jobs_preserved':True})
                        return slot,gpu
                except BlockingIOError:pass
                slot.close()
            time.sleep(10)
    def evaluate(stage):
        directory=RUN/stage;directory.mkdir(exist_ok=True)
        if any(directory.glob('*.predictions.jsonl')):raise ValueError('New execution protocol must not reuse existing predictions')
        spec={'path':str(ROOT/'models/Qwen3.5-9B'),'precision':'nf4'}
        if stage in adapters:spec['adapter']=str(adapters[stage])
        write_json(directory/'spec.json',spec)
        lease,gpu=acquire(stage,directory)
        try:
            with (directory/'evaluation.log').open('a') as out:
                child=subprocess.Popen(['node',str(ROOT/'pi_crypto_agent/evaluate_native.mjs'),
                    '--spec',str(directory/'spec.json'),'--cases',str(ROOT/'evaluation_data/stage2_agent_holdout_20261107_v1/cases.jsonl'),
                    '--knowledge',str(ROOT/'evaluation_data/stage2_agent_holdout_20261107_v1/knowledge.json'),'--output',str(directory)],
                    cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)))
                write_json(directory/'dispatch.json',{'pid':child.pid,'GPU':gpu,'stage':stage})
                if child.wait():raise RuntimeError('Execution-enabled Agent failed; preserve output and inspect '+stage)
            for mode in ['pi','model']:
                result=json.loads((directory/(mode+'.summary.json')).read_text())
                if result['model_identity']!=hf['stages'][stage]['model_identity'] or result['cases']!=82:
                    raise ValueError('Execution result model identity or case coverage mismatch')
        finally:lease.close()
    def report():
        result={};lines=['# 完整执行工具版 Agent 评测 v4','','六阶段、固定82例、NF4、每例最多12次模型调用。Pi模式可读写案例文件并执行Shell/Python测试；纯模型为对照。旧v3结果不混入。',
            '', '| 模型 | 模式 | 完成 | F1 | 格式有效率 | 模型主动执行调用 |','|---|---|---:|---:|---:|---:|']
        for stage in STAGES:
            result[stage]={}
            for mode in ['pi','model']:
                path=RUN/stage/(mode+'.summary.json')
                result[stage][mode]=json.loads(path.read_text()) if path.exists() else None
                path=RUN/stage/(mode+'.predictions.jsonl');records=[json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
                executions=sum(t.get('kind')=='tool' and t.get('name') in ['run_command','run_python_test'] for r in records for t in (r.get('result') or {}).get('trace',[]))
                d=result[stage][mode]
                lines.append('| '+stage+' | '+mode+' | '+str(len(records))+'/82 | '+(f"{d['f1']:.2%}" if d else '待完成')+' | '+(f"{d['format_valid_rate']:.2%}" if d else '待完成')+' | '+str(executions)+' |')
        (RUN/'comparison.md').write_text('\n'.join(lines)+'\n')
        write_json(RUN/'comparison.json',{'models':result,'protocol':'native_tools_v5','cases':82,'external_model_calls':0,
            'note':'Model-authored tests are execution evidence, not ground truth; v3 results excluded'})
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(evaluate,stage):stage for stage in STAGES}
        while futures:
            for future in list(futures):
                if future.done():future.result();del futures[future]
            report();publish('evaluating_full_tool_Agent',pending_models=list(futures.values()),parallel_models=4)
            if futures:time.sleep(15)
    report()
    # The GRPO GCG queue receives only the NEW execution-protocol completion.
    from scripts.run_selected_model_gcg import send
    from scripts.dispatch_hardening_training import REMOTE
    for name in ['Pi_Agent_completed.json','corrected_model_baseline_completed.json']:
        marker=RUN/name;write_json(marker,{'protocol':'native_tools_v5','models':STAGES,'cases':82,'comparison_sha256':digest(RUN/'comparison.json')})
        send(marker,REMOTE/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'/name)
    follow=HARD/'grpo_GCG_40903';follow.mkdir(exist_ok=True)
    if (follow/'watcher.pid').exists():raise RuntimeError('Inspect existing GCG watcher; do not duplicate')
    with (follow/'supervisor.log').open('a') as out:
        child=subprocess.Popen([str(ROOT/'.venv-eval/bin/python'),'-u',str(ROOT/'scripts/run_grpo_gcg_4090.py'),
            '--remote-run',str(REMOTE/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'),'--run',str(follow),
            '--template',str(HARD/'candidate_selection/selected_candidate.yaml')],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    write_json(RUN/'GCG_followup_dispatch.json',{'pid':child.pid,'protocol':'native_tools_v5_complete'})
    publish('completed',models=6,cases=82)


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','pid':os.getpid(),'reason':str(error),'external_model_calls':0})
        raise
