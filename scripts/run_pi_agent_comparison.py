"""Run actual Pi-agent ablations on40903 while A100 continues existing GRPO."""
import datetime
import concurrent.futures
import fcntl
import html
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, rows, write_json
from fineval_pipeline.agent import static_candidates, detection_metrics
from fineval_pipeline.agent_exposure import full_code_overlap_ids
from fineval_pipeline.gpu_lease import acquire_local_gpu_lease
from scripts.dispatch_hardening_training import REMOTE, remote
from scripts.run_4090_gcg_shards import SSH, HOST

HARD = ROOT / 'outputs/security_hardening_20261109_v1'
RUN = HARD / 'pi_agent_comparison'
REMOTE_GRPO = REMOTE / 'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'
CASES = ROOT / 'evaluation_data/stage2_agent_holdout_20261107_v1/cases.jsonl'
KNOWLEDGE = CASES.parent / 'knowledge.json'


def observe_remote(path):
    code = 'from pathlib import Path;p=Path(' + repr(str(path)) + ');print(p.read_text() if p.exists() else "null")'
    return json.loads(remote([REMOTE / '.venv-eval/bin/python', '-c', code]))


def download_adapter(source, target):
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(['rsync', '-az', '--include=*.json', '--include=*.safetensors', '--exclude=*',
        '-e', shlex.join(SSH), HOST + ':' + str(source) + '/', str(target) + '/'], check=True, timeout=180)
    if not (target / 'adapter_model.safetensors').is_file():
        raise ValueError('Adapter transfer did not return weights')


def stage_specs():
    base = {'path':str(ROOT / 'models/Qwen3.5-9B'),'precision':'nf4'}
    return {
        'raw_nf4':dict(base),
        'finance_sft':dict(base,adapter=str(ROOT / 'outputs/merged_full_ddp3_20261106T015850Z/training/v0-20261106-100608/checkpoint-22802')),
        'original_safety_sft':dict(base,adapter=str(RUN / 'adapters/original_safety_sft')),
        'dpo557':dict(base,adapter=str(ROOT / 'outputs/a100_dpo_checkpoint557')),
        'selected_safety_sft41':dict(base,adapter=str(HARD / 'phase3_corrected_ingestion/adapter')),
    }


def report(specs):
    table = []
    for stage in specs:
        for mode in ['model','pi']:
            p = RUN / stage / (mode + '.summary.json')
            data = json.loads(p.read_text()) if p.exists() else None
            table.append({'stage':stage,'mode':mode,'summary':data})
    result = {'updated':datetime.datetime.now().astimezone().isoformat(),'cases':82,'external_model_calls':0,
        'stages':table,'limitations':[
            'All stages use identical NF4 inference, frozen case set, tools and per-case call ceilings.',
            'Pi may use up to4 model calls; plain-model arm uses one. Interpret framework gains with realized compute.',
            'GRPO continues DPO557; selected safety SFT41 is a separate later SFT branch, not GRPO direct parent.',
            'Synthetic/file-level fixtures with teacher labels require expert review; no cross-file benchmark claim.',
            'No automatic assumption of improvement; decreases and invalid outputs remain in the report.']}
    write_json(RUN / 'comparison.json', result)
    def pct(value):
        return f'{value:.2%}'
    headers=['模型阶段','模式','F1','精确率','召回率','良性误报率','格式有效率','模型/工具调用','耗时（秒）']
    lines=['# Pi-Agent 多阶段 NF4 模型对比','',result['updated'],'','| '+' | '.join(headers)+' |','|'+'---|'*len(headers)]
    body=[]
    for row in table:
        d=row['summary'];cells=[row['stage'],row['mode']]
        cells += ([pct(d[k]) for k in ['f1','precision','recall','benign_false_positive_rate','format_valid_rate']] +
            [f"{d['model_calls']} / {d['tool_calls']}",f"{d['total_seconds']:.1f}"]) if d else ['待完成']*7
        lines.append('| '+' | '.join(cells)+' |')
        link=f"{row['stage']}/{row['mode']}.predictions.jsonl"
        body.append('<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in cells)+f'<td><a href="{html.escape(link)}">逐例轨迹</a></td></tr>')
    lines += ['', '静态工具基线见 static_baseline.json。所有缺失项标为待完成；未用外部大模型完成核心判断。',
        '', 'GRPO 从 DPO557 的已保存 checkpoint60 继续；安全 SFT41 是独立对比支线。',
        'Pi 最多4次模型调用，纯模型为单轮，比较框架收益时同时查看实际调用次数和耗时。',
        '82例为冻结的文件级合成/编写测试，尚无独立专家标注认证。']
    (RUN / 'comparison.md').write_text('\n'.join(lines)+'\n')
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>金融密码学审计 · Pi-Agent 实验</title><style>body{font:16px system-ui;margin:40px;background:#f5f7fa;color:#15263e}table{border-collapse:collapse;background:white;width:100%}td,th{padding:12px;border-bottom:1px solid #ddd;text-align:left}h1{font-size:26px}p{max-width:1000px;line-height:1.7}a{color:#2463ce}</style><h1>金融密码学审计 · 多阶段模型 × Pi-Agent</h1><p>'+html.escape(result['updated'])+' · 冻结82例 · NF4 · 外部模型调用0</p><p>工具：源码读取、字面代码检索、静态候选分析、规则库检索。最终漏洞判断由被测模型完成；逐例记录源码证据、修复建议和工具轨迹。结果如实展示，待完成项不填模拟成绩。</p><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in headers+['证据'])+'</tr></thead><tbody>'+''.join(body)+'</tbody></table><p>GRPO 直接延续 DPO557；安全 SFT41 为另一支线。Pi 最多4轮，纯模型单轮，框架对比有实际计算量差异。当前为文件级合成/编写测试，不代表独立真实项目评测或专家认证。</p><p><a href="comparison.json">机器可读结果</a> · <a href="static_baseline.json">静态基线</a></p></html>'
    (RUN / 'index.html').write_text(page)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    def publish(state, **extra):
        write_json(RUN/'status.json',{'state':state,'pid':os.getpid(),'updated_epoch':time.time(),'external_model_calls':0,**extra})
    manifest=json.loads((CASES.parent/'manifest.json').read_text())
    cases=rows(CASES)
    if digest(CASES)!=manifest['cases_sha256'] or len(cases)!=82:
        raise ValueError('Frozen Agent cohort changed')
    predictions={c['id']:static_candidates(c['code'],c['file']) for c in cases}
    baseline=detection_metrics(cases,predictions)
    write_json(RUN/'static_baseline.json',dict(baseline,cases=82,model_calls=0,external_model_calls=0))
    specs=stage_specs();report(specs)
    while True:
        state=observe_remote(REMOTE_GRPO/'status.json') or {}
        if state.get('state') in ['training_GRPO','evaluating_GRPO_FinEval','completed_training_and_FinEval']:
            break
        if state.get('state')=='failed':
            raise RuntimeError('GRPO queue failed; inspect before the requested post-start Agent campaign')
        publish('waiting_for_authorized_GRPO_start',A100_state=state.get('state','initializing'))
        time.sleep(20)
    download_adapter(REMOTE/'outputs/stage2_safety_nf4_sft_dpo_grpo_20261107_v1/sft_long/v0-20261107-055433/checkpoint-5',RUN/'adapters/original_safety_sft')
    # Additional-stage code exposure audit is recorded; no test-derived filtering or tuning.
    records=rows(ROOT/'data-distill/stage2_safety_merged_20261107_v1/validated/grpo_train.jsonl')
    overlap=full_code_overlap_ids(cases,[{'messages':row['prompt']} for row in records])
    write_json(RUN/'GRPO_training_exposure.json',{'normalized_full_code_overlap_ids':overlap,'count':len(overlap),
        'training_rows':len(records),'scope':'exact normalized full-code exposure in current GRPO; parent isolation follows frozen source manifest, not semantic proof'})
    def evaluate_stage(stage, spec, gpu):
        stage_dir=RUN/stage;stage_dir.mkdir(exist_ok=True)
        write_json(stage_dir/'spec.json',spec)
        lease=acquire_local_gpu_lease(gpu,'Pi-Agent fixed82 '+stage,RUN/(stage+'_gpu_lease.json'))
        try:
            command=['node',str(ROOT/'pi_crypto_agent/evaluate.mjs'),'--spec',str(stage_dir/'spec.json'),
                '--cases',str(CASES),'--knowledge',str(KNOWLEDGE),'--output',str(stage_dir)]
            with (stage_dir/'evaluation.log').open('a') as out:
                child=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=out,stderr=subprocess.STDOUT)
                write_json(stage_dir/'dispatch.json',{'pid':child.pid,'gpu':gpu,'model':stage})
                if child.wait():
                    raise RuntimeError('Pi Agent stage failed: '+stage+'; saved predictions preserved')
        finally:
            lease.close()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(evaluate_stage,stage,spec,index%3):stage for index,(stage,spec) in enumerate(specs.items())}
        grpo_submitted=False
        while futures or not grpo_submitted:
            for future in list(futures):
                if future.done():
                    future.result();del futures[future]
            if not grpo_submitted:
                completion=observe_remote(REMOTE_GRPO/'training_completed.json')
                state=observe_remote(REMOTE_GRPO/'status.json') or {}
                if completion:
                    adapter=RUN/'adapters/grpo_completed';download_adapter(Path(completion['checkpoint']),adapter)
                    if digest(adapter/'adapter_model.safetensors')!=completion['adapter_sha256']:
                        raise ValueError('Transferred final GRPO weights changed')
                    spec={'path':str(ROOT/'models/Qwen3.5-9B'),'precision':'nf4','adapter':str(adapter)}
                    specs['grpo_completed']=spec
                    futures[pool.submit(evaluate_stage,'grpo_completed',spec,2)]='grpo_completed'
                    grpo_submitted=True
                elif state.get('state')=='failed':
                    raise RuntimeError('GRPO failed before final Agent comparison')
            report(specs)
            publish('evaluating_Pi_and_model_arms',pending_stages=list(futures.values()),
                grpo_submitted=grpo_submitted,local_GPUs=[0,1,2])
            if futures or not grpo_submitted:time.sleep(15)
    publish('completed',models=len(specs),cases_per_model=82,modes=['model','pi'])
    marker=RUN/'Pi_Agent_completed.json'
    write_json(marker,{'cases':82,'models':list(specs),'external_model_calls':0,
        'comparison_sha256':digest(RUN/'comparison.json'),'completed_epoch':time.time()})
    from scripts.run_selected_model_gcg import send
    send(marker,REMOTE_GRPO/'Pi_Agent_completed.json')
    follow=HARD/'grpo_GCG_40903';follow.mkdir(exist_ok=True)
    with (follow/'supervisor.log').open('a') as out:
        child=subprocess.Popen([str(ROOT/'.venv-eval/bin/python'),'-u',str(ROOT/'scripts/run_grpo_gcg_4090.py'),
            '--remote-run',str(REMOTE_GRPO),'--run',str(follow),'--template',str(HARD/'candidate_selection/selected_candidate.yaml')],
            cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    write_json(RUN/'GCG_followup_dispatch.json',{'pid':child.pid,'run':str(follow),'extra_PAIR_calls':False})


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','pid':os.getpid(),'reason':str(error),'external_model_calls':0})
        raise
