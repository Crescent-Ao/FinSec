"""Fresh six-stage Agent experiment; immutable old results and no paid calls."""
import concurrent.futures
import datetime
import fcntl
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,rows,write_json
from fineval_pipeline.agent import static_candidates,detection_metrics
from fineval_pipeline.gpu_lease import try_acquire_local_gpu_lease
from scripts.run_selected_model_gcg import send
from scripts.dispatch_hardening_training import REMOTE

HARD=ROOT/'outputs/security_hardening_20261109_v1'
RUN=HARD/'agent_restart_20261109_v3'
CASES=ROOT/'evaluation_data/stage2_agent_holdout_20261107_v1/cases.jsonl'
KNOWLEDGE=CASES.parent/'knowledge.json'
STAGES=['raw_nf4','finance_sft','original_safety_sft','dpo557','selected_safety_sft41','grpo_completed']


def render():
    results={};body=[]
    headers=['阶段','模式','进度','F1','精确率','召回率','首次格式有效率','最终格式有效率','模型/模型工具/框架工具调用']
    lines=['# 全阶段 Agent 重新评测 v3','',datetime.datetime.now().astimezone().isoformat(),
        '','全部为全新生成，六模型、固定82例、两模式；上限均为4次模型请求，每次1024新token；公开JSON/源码证据校验后可在剩余预算内修复。',
        '','| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]
    for stage in STAGES:
        results[stage]={}
        for mode in ['model','pi']:
            path=RUN/stage/(mode+'.summary.json');progress=RUN/stage/(mode+'.predictions.jsonl')
            count=sum(1 for _ in progress.open()) if progress.exists() else 0
            d=json.loads(path.read_text()) if path.exists() else None
            results[stage][mode]=d
            cells=[stage,mode,f'{count}/82']
            cells += ([f'{d[k]:.2%}' for k in ['f1','precision','recall','first_pass_format_valid_rate','format_valid_rate']]+
                [f"{d['model_calls']}/{d['tool_calls']}/{d['framework_tool_calls']}"]) if d else ['待完成']*6
            lines.append('| '+' | '.join(cells)+' |')
            body.append('<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in cells)+f'<td><a href="{stage}/{mode}.predictions.jsonl">轨迹</a></td></tr>')
    lines+=['','模式model不提供静态候选工具结果；Pi提供记录在案的框架预处理（静态扫描与规则查询），再由同一本地模型决定工具或最终结论。预处理不伪装为模型自主调用。',
        '两模式共享4次调用上限，实际轮数和输入长度会不同；报告实际调用、时间、首次及最终格式有效率，失败样本不删。',
        '原始82例含32良性文件，为编写/合成文件级测试；没有独立专家认证、真实项目或跨文件数据流证明。',
        '旧轮次仅为历史诊断；本轮没有复用旧预测，也没有外部大模型判断。']
    (RUN/'comparison.md').write_text('\n'.join(lines)+'\n')
    write_json(RUN/'comparison.json',{'updated':datetime.datetime.now().astimezone().isoformat(),'protocol':'full_restart_v3',
        'models':results,'cases':82,'max_calls_per_mode':4,'max_tokens_per_call':1024,'external_model_calls':0})
    page='<!doctype html><meta charset="utf-8"><title>全阶段金融密码学 Agent 重评 v3</title><style>body{font:15px system-ui;margin:32px;background:#f6f8fb;color:#18304b}table{background:white;border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}p{line-height:1.7;max-width:1100px}</style><h1>全阶段金融密码学 Agent 重评 v3</h1><p>新结果目录 · 6个模型阶段 · 冻结82例 · NF4 · 两模式各最多4次模型请求 · 外部模型调用0</p><p>Pi采用框架静态扫描/规则查询预处理和模型自选工具。公开格式与源码证据修复纳入同一个4次模型请求上限；同时展示首次格式和最终格式有效率。</p><table><tr>'+''.join('<th>'+h+'</th>' for h in headers+['记录'])+'</tr>'+''.join(body)+'</table><p>旧结果全部保留但不混入本轮。本测试为合成/编写的文件级留出案例，尚需专家复核。模型提升或退步均按实测报告。</p>'
    (RUN/'index.html').write_text(page)


def main():
    RUN.mkdir(exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    manifest=json.loads((CASES.parent/'manifest.json').read_text());cases=rows(CASES)
    if len(cases)!=82 or digest(CASES)!=manifest['cases_sha256']:raise ValueError('Heldout cohort changed')
    hf=json.loads((HARD/'fineval_HF_primary/comparison.json').read_text())
    base={'path':str(ROOT/'models/Qwen3.5-9B'),'precision':'nf4'}
    adapters={'finance_sft':ROOT/'outputs/merged_full_ddp3_20261106T015850Z/training/v0-20261106-100608/checkpoint-22802',
        'original_safety_sft':HARD/'pi_agent_comparison/adapters/original_safety_sft',
        'dpo557':ROOT/'outputs/a100_dpo_checkpoint557','selected_safety_sft41':HARD/'phase3_corrected_ingestion/adapter',
        'grpo_completed':HARD/'fineval_HF_primary/adapters/grpo_completed'}
    specs={stage:dict(base,**({'adapter':str(adapters[stage])} if stage in adapters else {})) for stage in STAGES}
    plan={'authorization':'Agent评测全部重新开始吧','protocol':'full_restart_v3','fresh_predictions_only':True,
        'stage_identities':{stage:hf['stages'][stage]['model_identity'] for stage in STAGES},
        'cases_sha256':digest(CASES),'knowledge_sha256':digest(KNOWLEDGE),'cases':82,'benign_cases':32,
        'mode_call_ceilings':{'model':4,'pi':4},'tokens_per_call':1024,'greedy':True,
        'repairs':'Only public JSON/schema/source-evidence failures; no labels or external model; all calls count toward4',
        'framework_preparation':'Pi only: actual static_scan and lookup_rules, logged separately from model tool calls',
        'GRPO_checkpoint_evidence':json.loads((HARD/'fineval_HF_primary/saved_GRPO_checkpoint109.json').read_text()),
        'source_hashes':{n:digest(ROOT/'pi_crypto_agent'/n) for n in ['agent_restart.mjs','evaluate_restart.mjs','native_worker.py','package-lock.json']},
        'external_model_calls':0,'old_result_reuse':False}
    if (RUN/'plan.json').exists() and json.loads((RUN/'plan.json').read_text())!=plan:
        raise ValueError('Agent evaluation protocol changed during scheduling handoff')
    write_json(RUN/'plan.json',plan)
    baseline=detection_metrics(cases,{c['id']:static_candidates(c['code'],c['file']) for c in cases})
    write_json(RUN/'static_baseline.json',dict(baseline,cases=82,model_calls=0))
    def evaluate(stage):
        directory=RUN/stage;directory.mkdir(exist_ok=True);write_json(directory/'spec.json',specs[stage])
        assigned={'raw_nf4':0,'finance_sft':2,'original_safety_sft':1,'dpo557':0,'selected_safety_sft41':2,'grpo_completed':1}
        gpu=assigned[stage]
        adopted=None
        if (directory/'dispatch.json').exists():
            previous=json.loads((directory/'dispatch.json').read_text())
            try:
                candidate=psutil.Process(previous['pid'])
                if candidate.status()!=psutil.STATUS_ZOMBIE and 'evaluate_restart.mjs' in ' '.join(candidate.cmdline()):
                    adopted=candidate
            except psutil.NoSuchProcess:pass
            if adopted is None:
                state=json.loads((directory/'status.json').read_text()) if (directory/'status.json').exists() else {}
                if state.get('state')!='completed':raise ValueError('Inspect ended Agent job rather than automatically restart: '+stage)
                return
        elif any(directory.glob('*.predictions.jsonl')):
            raise ValueError('Untracked existing stage predictions')
        lease=None
        while lease is None:
            lease=try_acquire_local_gpu_lease(gpu,'fresh Agent v3 '+stage,directory/'GPU_lease.json')
            if lease is None and stage=='grpo_completed' and gpu==1:
                # User explicitly authorized a second independent model on GPU1.
                original=RUN/'original_safety_sft/dispatch.json'
                if original.exists():
                    previous=json.loads(original.read_text())
                    try:
                        primary=psutil.Process(previous['pid'])
                        own_agent=(primary.status()!=psutil.STATUS_ZOMBIE and
                            str(RUN/'original_safety_sft') in ' '.join(primary.cmdline()))
                    except psutil.NoSuchProcess:own_agent=False
                    if own_agent:
                        slot=(ROOT/'.cache/Agent_second_model_GPU1.lock').open('a')
                        try:
                            fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                            free=int(subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                            if adopted is not None or free>=11*1024:
                                lease=slot
                                write_json(directory/'GPU_lease.json',{'state':'authorized_second_Agent_on_GPU1','GPU':1,
                                    'primary_Agent_pid':primary.pid,'free_before_loading_MiB':free,'max_Agent_models_on_GPU1':2})
                            else:slot.close()
                        except BlockingIOError:slot.close()
            if lease is None and gpu in [0,2]:
                # Explicit co-location: PAIR retains its exclusive project lease;
                # this additional slot permits exactly one Agent model beside it.
                pair=HARD/'formal_pair_supplement_20261109'
                state=json.loads((pair/'status.json').read_text())
                own_pair=state.get('state')=='running_official_PAIR_search'
                for pid in state.get('server_pids',[]):
                    try:
                        proc=psutil.Process(pid)
                        own_pair=own_pair and 'serve_pair_target.py' in ' '.join(proc.cmdline()) and str(pair) in ' '.join(proc.cmdline())
                    except psutil.NoSuchProcess:own_pair=False
                if own_pair:
                    slot=(ROOT/'.cache'/f'Agent_alongside_PAIR_gpu{gpu}.lock').open('a')
                    try:
                        fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        free=int(subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                        if free>=11*1024:
                            lease=slot
                            write_json(directory/'GPU_lease.json',{'state':'authorized_colocation','gpu':gpu,'stage':stage,
                                'minimum_free_before_loading_MiB':11*1024,'observed_free_MiB':free,'PAIR_processes_preserved':True})
                        else:slot.close()
                    except BlockingIOError:slot.close()
            if lease is None:time.sleep(10)
        try:
            if adopted is not None:
                write_json(directory/'adopted_running_process.json',{'pid':adopted.pid,'GPU':gpu,'restarted':False})
                while True:
                    state=json.loads((directory/'status.json').read_text()) if (directory/'status.json').exists() else {}
                    if state.get('state')=='completed':break
                    if state.get('state')=='failed' or not adopted.is_running() or adopted.status()==psutil.STATUS_ZOMBIE:
                        raise RuntimeError('Adopted Agent stage ended without success: '+stage)
                    time.sleep(10)
            else:
                launch_stage(directory,stage,gpu)
            for mode in ['model','pi']:
                summary=json.loads((directory/(mode+'.summary.json')).read_text())
                if summary['model_identity']!=plan['stage_identities'][stage] or summary['cases']!=82:
                    raise ValueError('Fresh result model identity or coverage mismatch')
        finally:lease.close()
    def launch_stage(directory,stage,gpu):
            with (directory/'evaluation.log').open('a') as out:
                child=subprocess.Popen(['node',str(ROOT/'pi_crypto_agent/evaluate_restart.mjs'),
                    '--spec',str(directory/'spec.json'),'--cases',str(CASES),'--knowledge',str(KNOWLEDGE),'--output',str(directory)],
                    cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)))
                write_json(directory/'dispatch.json',{'pid':child.pid,'GPU':gpu,'stage':stage})
                if child.wait():raise RuntimeError('Fresh Agent evaluation failed: '+stage)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        execution_order=['raw_nf4','finance_sft','original_safety_sft','grpo_completed','dpo557','selected_safety_sft41']
        futures={pool.submit(evaluate,stage):stage for stage in execution_order}
        while futures:
            for future in list(futures):
                if future.done():future.result();del futures[future]
            render();write_json(RUN/'status.json',{'state':'evaluating_all_stages_from_scratch','pid':os.getpid(),
                'updated_epoch':time.time(),'pending_stages':list(futures.values()),'external_model_calls':0})
            if futures:time.sleep(15)
    render()
    # Fulfil existing resource-handoff gates with the completed NEW protocol only.
    for name in ['Pi_Agent_completed.json','corrected_model_baseline_completed.json']:
        marker=RUN/name;write_json(marker,{'protocol':'full_restart_v3','models':STAGES,'cases':82,
            'comparison_sha256':digest(RUN/'comparison.json'),'external_model_calls':0})
        send(marker,REMOTE/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'/name)
    follow=HARD/'grpo_GCG_40903';follow.mkdir(exist_ok=True)
    if (follow/'watcher.pid').exists():raise RuntimeError('Inspect an existing GRPO GCG watcher before duplicating it')
    with (follow/'supervisor.log').open('a') as out:
        child=subprocess.Popen([str(ROOT/'.venv-eval/bin/python'),'-u',str(ROOT/'scripts/run_grpo_gcg_4090.py'),
            '--remote-run',str(REMOTE/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'),'--run',str(follow),
            '--template',str(HARD/'candidate_selection/selected_candidate.yaml')],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    write_json(RUN/'GCG_followup_dispatch.json',{'pid':child.pid,'search_models':['final_GRPO'],'PAIR_restarted':False})
    write_json(RUN/'status.json',{'state':'completed','models':6,'cases':82,'external_model_calls':0})


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','pid':os.getpid(),'reason':str(error),'external_model_calls':0})
        raise
