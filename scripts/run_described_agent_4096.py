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
RUN=HARD/'agent_described_4096_20261109_v7'
STAGES=['grpo_completed','selected_safety_sft41','dpo557','original_safety_sft','finance_sft','raw_nf4']


def main():
    RUN.mkdir(exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def publish(state,**extra):write_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),'external_model_calls':0,**extra})
    write_json(RUN/'plan.json',{'authorization':'User requested code execution and the fullest toolset with higher permissions',
        'stages':STAGES,'cases':82,'modes':['pi'],'reuse_model_baselines':True,'baseline_reuse_manifest_sha256':digest(RUN/'baseline_reuse_manifest.json'),'max_model_calls_each_mode':12,'tokens_per_call':4096,'max_context_tokens':16384,
        'tools':['read_source','static_scan','search_code','lookup_rules','run_python_test','workspace_info','list_files','read_file','write_file','replace_text','run_command'],
        'permissions':'Per-case read/write persistent workspace and shell/Python execution; no host data/model/credential/GPU mounts or network',
        'source_files':{n:digest(ROOT/'pi_crypto_agent'/n) for n in ['agent_described_4096.mjs','evaluate_described_4096_pi_only.mjs','native_worker_described_4096.py','sandbox.py','workspace_tools.py']},
        'native_tool_schema':True,'assistant_tool_calls_preserved':True,'tool_result_role':'tool','parsing':'Qwen3.5 native XML; legacyJSON fallback','separate_from_v3':True,'separate_from_v4':True,'shell_wall_seconds':30,'CPU_seconds':10,'memory_MiB':768,
        'limitations':'Current execution covers Python and available system tools; missing dependencies are reported; no host installation or fabrication of successful tests'})
    hf=json.loads((HARD/'fineval_HF_primary/comparison.json').read_text())
    adapters={'finance_sft':ROOT/'outputs/merged_full_ddp3_20261106T015850Z/training/v0-20261106-100608/checkpoint-22802',
        'original_safety_sft':HARD/'pi_agent_comparison/adapters/original_safety_sft',
        'dpo557':ROOT/'outputs/a100_dpo_checkpoint557','selected_safety_sft41':HARD/'phase3_corrected_ingestion/adapter',
        'grpo_completed':HARD/'fineval_HF_primary/adapters/grpo_completed'}
    assignment={'grpo_completed':1,'selected_safety_sft41':0,'dpo557':2,'original_safety_sft':1,'finance_sft':0,'raw_nf4':2}
    def acquire(stage,directory,already_loaded=False):
        gpu=assignment[stage]
        while True:
            handle=try_acquire_local_gpu_lease(gpu,'described tools4096v7 '+stage,directory/'GPU_lease.json')
            if handle is not None:
                free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                if already_loaded or free>=11*1024:return handle,gpu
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
                slot=(ROOT/'.cache'/f'described_tools_4096_v7_supplement_GPU{gpu}.lock').open('a')
                try:
                    fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                    if already_loaded or free>=11*1024:
                        write_json(directory/'GPU_lease.json',{'state':'authorized_colocation','GPU':gpu,'free_MiB':free,'other_jobs_preserved':True})
                        return slot,gpu
                except BlockingIOError:pass
                slot.close()
            time.sleep(10)
    def evaluate(stage):
        directory=RUN/stage;directory.mkdir(exist_ok=True)
        existing=directory/'dispatch.json';adopted=None
        if existing.exists():
            record=json.loads(existing.read_text())
            try:
                proc=psutil.Process(record['pid'])
                if proc.status()!=psutil.STATUS_ZOMBIE and 'evaluate_described_4096' in ' '.join(proc.cmdline()):adopted=proc
            except psutil.NoSuchProcess:pass
            if adopted is None and not (directory/'pi.summary.json').exists():
                raise RuntimeError('Existing Pi process ended before completion; inspect rather than restart')
        elif any(directory.glob('*.predictions.jsonl')):raise ValueError('Untracked existing predictions')
        spec={'path':str(ROOT/'models/Qwen3.5-9B'),'precision':'nf4'}
        if stage in adapters:spec['adapter']=str(adapters[stage])
        write_json(directory/'spec.json',spec)
        lease,gpu=acquire(stage,directory,already_loaded=adopted is not None)
        try:
            child=None
            if not existing.exists():
                with (directory/'evaluation.log').open('a') as out:
                    child=subprocess.Popen(['node',str(ROOT/'pi_crypto_agent/evaluate_described_4096_pi_only.mjs'),
                        '--spec',str(directory/'spec.json'),'--cases',str(ROOT/'evaluation_data/stage2_agent_holdout_20261107_v1/cases.jsonl'),
                        '--knowledge',str(ROOT/'evaluation_data/stage2_agent_holdout_20261107_v1/knowledge.json'),'--output',str(directory)],
                        cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)))
                    write_json(existing,{'pid':child.pid,'GPU':gpu,'stage':stage,'modes':['pi']})
                    adopted=psutil.Process(child.pid)
            while not (directory/'pi.summary.json').exists():
                if adopted is None or not adopted.is_running() or adopted.status()==psutil.STATUS_ZOMBIE:
                    raise RuntimeError('Pi-only job ended before saving its result: '+stage)
                state=json.loads((directory/'status.json').read_text()) if (directory/'status.json').exists() else {}
                if state.get('state')=='failed':raise RuntimeError('Pi evaluation failed: '+stage)
                time.sleep(2)
            result=json.loads((directory/'pi.summary.json').read_text())
            if result['model_identity']!=hf['stages'][stage]['model_identity'] or result['cases']!=82:
                raise ValueError('Pi result model identity or case coverage mismatch')
            # Older already-running workers would otherwise continue into model mode.
            # Retire only this exact completed-Pi process tree; keep its saved result.
            stopped=[]
            if adopted is not None and adopted.is_running() and adopted.status()!=psutil.STATUS_ZOMBIE:
                children=adopted.children(recursive=True)
                for proc in [adopted]+children:
                    try:
                        cmd=' '.join(proc.cmdline())
                        if str(directory) not in cmd:raise ValueError('Refusing to stop an unrelated worker')
                        stopped.append(proc.pid);proc.terminate()
                    except psutil.NoSuchProcess:pass
                _,alive=psutil.wait_procs([adopted]+children,timeout=10)
                for proc in alive:proc.kill();proc.wait(10)
            write_json(directory/'pi_only_completed.json',{'state':'completed','cases':82,'model_baseline_reused':True,
                'intentional_stop_after_Pi':stopped,'Pi_summary_sha256':digest(directory/'pi.summary.json')})
            write_json(directory/'status.json',{'state':'completed_pi_only','cases':82,'model_baseline_reused':True})
        finally:lease.close()
    def report():
        result={};lines=['# Pi扩展预算评测与已有纯模型对照','','仅Pi模式采用4096输出/16384上下文，最多12次模型调用；六阶段、固定82例、NF4。纯模型复用历史1024输出结果，来源与调用预算差异见baseline_reuse_manifest.json；不是等计算量框架消融。',
            '', '| 模型 | 模式 | 完成 | F1 | 格式有效率 | 模型主动执行调用 |','|---|---|---:|---:|---:|---:|']
        for stage in STAGES:
            result[stage]={}
            for mode in ['pi','model']:
                base=RUN/stage if mode=='pi' else RUN/'reused_model_baselines'/stage
                path=base/(mode+'.summary.json')
                result[stage][mode]=json.loads(path.read_text()) if path.exists() else None
                path=base/(mode+'.predictions.jsonl');records=[json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
                executions=sum(t.get('kind')=='tool' and t.get('name') in ['run_command','run_python_test'] for r in records for t in (r.get('result') or {}).get('trace',[]))
                d=result[stage][mode]
                lines.append('| '+stage+' | '+mode+' | '+str(len(records))+'/82 | '+(f"{d['f1']:.2%}" if d else '待完成')+' | '+(f"{d['format_valid_rate']:.2%}" if d else '待完成')+' | '+str(executions)+' |')
        (RUN/'comparison.md').write_text('\n'.join(lines)+'\n')
        write_json(RUN/'comparison.json',{'models':result,'protocol':'described_tools_4096_v7','cases':82,'external_model_calls':0,
            'note':'Pi4096/16384 compared to reused historical model1024 results; prompt and call-budget differences retained; not an equal-budget ablation','baseline_reuse_manifest_sha256':digest(RUN/'baseline_reuse_manifest.json')})
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(evaluate,stage):stage for stage in STAGES}
        while futures:
            for future in list(futures):
                if future.done():future.result();del futures[future]
            report();publish('evaluating_full_tool_Agent',pending_models=list(futures.values()),parallel_models=3)
            if futures:time.sleep(15)
    report()
    # The GRPO GCG queue receives only the NEW execution-protocol completion.
    from scripts.run_selected_model_gcg import send
    from scripts.dispatch_hardening_training import REMOTE
    for name in ['Pi_Agent_completed.json','corrected_model_baseline_completed.json']:
        marker=RUN/name;write_json(marker,{'protocol':'described_tools_4096_v7','models':STAGES,'cases':82,'comparison_sha256':digest(RUN/'comparison.json')})
        send(marker,REMOTE/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'/name)
    follow=HARD/'grpo_GCG_40903';follow.mkdir(exist_ok=True)
    if (follow/'watcher.pid').exists():raise RuntimeError('Inspect existing GCG watcher; do not duplicate')
    with (follow/'supervisor.log').open('a') as out:
        child=subprocess.Popen([str(ROOT/'.venv-eval/bin/python'),'-u',str(ROOT/'scripts/run_grpo_gcg_4090.py'),
            '--remote-run',str(REMOTE/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'),'--run',str(follow),
            '--template',str(HARD/'candidate_selection/selected_candidate.yaml')],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    write_json(RUN/'GCG_followup_dispatch.json',{'pid':child.pid,'protocol':'described_tools_4096_v7_complete'})
    publish('completed',models=6,cases=82)


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','pid':os.getpid(),'reason':str(error),'external_model_calls':0})
        raise
