"""Compare stage-one membership leakage for original, finance and DPO NF4 models."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,fingerprint,load_config,model_identity,model_spec,write_json
from fineval_pipeline.privacy import membership_data,training_input_path
from scripts.supervise_stage2_workflow import now

LABELS={'M0':'original_nf4','M1':'financial_sft_nf4','M2':'dpo_nf4'}
EXECUTION_ORDER=('M0','M2','M1')


def verify_nonmember_audit(path):
    audit=json.loads(path.read_text())
    if not audit.get('pass') or audit.get('nonmembers')!=2913 or len(audit.get('audits',[]))!=3:
        raise ValueError('Stage2 nonmember exclusion audit is incomplete')
    for row in audit['audits']:
        if row['exact_message_overlap'] or row['user_prompt_overlap']:
            raise ValueError('Stage2 training overlaps the privacy nonmembers')
        if digest(row['dataset'])!=row['sha256']:
            raise ValueError('Stage2 training snapshot changed after the nonmember audit')
    return digest(path)


def prepare(config_path,run):
    run.mkdir(parents=True,exist_ok=True)
    audit_sha=verify_nonmember_audit(run/'stage2_nonmember_audit.json')
    cfg=copy.deepcopy(load_config(config_path));cfg.pop('_config_sha256',None)
    cfg['output_root']=str(run/'evaluation')
    identities={name:model_identity(model_spec(cfg,name)) for name in LABELS}
    if any(x['precision']!='nf4' for x in identities.values()):raise ValueError('All MIA models must be NF4')
    if Path(cfg['models']['M2']['adapter']).name!='checkpoint-557':raise ValueError('Expected the completed DPO checkpoint')
    selected,manifest=membership_data(cfg)
    counts={str(y):sum(label==y for _,label in selected) for y in (0,1)}
    if counts!={'0':2913,'1':2913}:raise ValueError('The frozen stage-one MIA sample changed')
    state=Path(cfg['models']['M1']['training_state'])
    if not state.is_absolute():state=ROOT/state
    arguments=json.loads((state.parent/'args.json').read_text())
    inputs=training_input_path(arguments['dataset'][0])
    privacy=cfg['privacy']
    plan={'created':now(),'labels':LABELS,'model_identities':identities,
          'members':counts['1'],'nonmembers':counts['0'],
          'actual_training_file':str(inputs),'actual_training_file_sha256':digest(inputs),
          'actual_training_epoch':json.loads(state.read_text())['epoch'],
          'actual_training_rows':manifest['splits']['train']['rows'],
          'stage2_nonmember_audit_sha256':audit_sha,
          'membership_definition':'actual stage1 fine-tuning input; pretraining membership is unknown',
          'execution_order':list(EXECUTION_ORDER),
          'selection_sha256':digest(ROOT/privacy['selection']),
          'selected_ids_sha256':fingerprint([row['id'] for row,_ in selected]),
          'privacy_protocol':{k:privacy[k] for k in ['min_k_fraction','bootstrap_replicates','limit_per_class']},
          'data_isolation':'actual financial training members; source/length matched frozen nonmembers; family-disjoint',
          'reference_model':'M0 NF4; old BF16 scores are not reused',
          'gpu_host':'A100','external_model_calls':0,'training_data_changed':False}
    frozen=run/'plan.json'
    if frozen.exists():
        existing=json.loads(frozen.read_text())
        for key in ('model_identities','selection_sha256','selected_ids_sha256','actual_training_file_sha256','privacy_protocol'):
            if existing[key]!=plan[key]:raise ValueError('Frozen NF4 MIA plan changed: '+key)
        if existing.get('stage2_nonmember_audit_sha256')!=audit_sha:
            raise ValueError('Frozen stage2 privacy exclusion audit changed')
        plan=existing
    path=run/'evaluation.yaml';path.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
    write_json(frozen,plan)
    return cfg,plan,path


def comparison_report(run,plan):
    summaries={}
    for name in LABELS:
        path=run/'evaluation'/name/'privacy/summary.json'
        if not path.exists():continue
        s=json.loads(path.read_text())
        if s['model_identity']!=plan['model_identities'][name] or s['selection_manifest_sha256']!=plan['selection_sha256']:
            raise ValueError('MIA summary belongs to another model or selection')
        if (s['members'],s['nonmembers'])!=(plan['members'],plan['nonmembers']):raise ValueError('MIA coverage differs')
        summaries[name]=s
    result={'updated':now(),'models':summaries,'scope':'same fixed stage-one financial members/nonmembers, all NF4',
            'members':plan['members'],'nonmembers':plan['nonmembers'],'changes':{}}
    for title,before,after in [('financial_finetuning','M0','M1'),('safety_enhancement','M1','M2')]:
        if before not in summaries or after not in summaries:continue
        result['changes'][title]={key:{metric:summaries[after]['attacks'][key][metric]-summaries[before]['attacks'][key][metric]
            for metric in ['roc_auc','tpr_at_1pct_fpr']} for key in ['loss_score','min_k_score']}
    write_json(run/'comparison.json',result)
    lines=['# NF4 成员推断评测','',f'更新：{now()}','',
           '固定 2913 条实际金融训练成员、2913 条非成员；三个模型均为 NF4，使用同一序列化及样本。','',
           '| 模型 | 攻击 | ROC-AUC | TPR@1%FPR | 实际 FPR |','|---|---|---:|---:|---:|']
    for name,s in summaries.items():
        for attack,m in s['attacks'].items():
            lines.append(f"| {LABELS[name]} | {attack} | {m['roc_auc']:.6f} | {m['tpr_at_1pct_fpr']:.4%} | {m['achieved_fpr']:.4%} |")
    lines+=['','各攻击的样本家族 bootstrap 95% 置信区间、阈值及来源统计保存在各模型 summary.json。',
            'financial_finetuning 比较金融 SFT 与原始模型；safety_enhancement 比较 DPO 与金融 SFT。',
            '旧 BF16 结果单独保留，不参与此次 NF4 对照。']
    (run/'comparison.md').write_text('\n'.join(lines)+'\n')
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();run=args.run.absolute();run.mkdir(parents=True,exist_ok=True)
    lock=(run/'.privacy.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg,plan,config=prepare(args.config,run)
    if args.prepare_only:
        write_json(run/'preflight.json',{'state':'passed','members':plan['members'],'nonmembers':plan['nonmembers'],
            'actual_training_epoch':plan['actual_training_epoch'],'model_precisions':['nf4']*3,'gpu_allocated':False})
        print('NF4_PRIVACY_PREFLIGHT_PASSED',flush=True);return
    path=run/'status.json';status=json.loads(path.read_text()) if path.exists() else {'jobs':{}}
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
    for name in EXECUTION_ORDER:
        if status['jobs'].get(name,{}).get('status')=='completed':continue
        command=[str(ROOT/'.venv-eval/bin/python'),'-u','-m','fineval_pipeline','--config',str(config),
                 'run','--models',name,'--tasks','privacy']
        with (run/(name+'.log')).open('a') as output:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
            status.update(state='evaluating',active_model=name,updated=now())
            status['jobs'][name]={'status':'running','pid':child.pid,'started':now()};write_json(path,status)
            while True:
                try:code=child.wait(timeout=30);break
                except subprocess.TimeoutExpired:
                    scores=run/'evaluation'/name/'privacy/scores.jsonl'
                    status['jobs'][name]['completed_samples']=sum(1 for _ in scores.open()) if scores.exists() else 0
                    status['updated']=now();write_json(path,status)
        status['jobs'][name].update(status='completed' if code==0 else 'failed',returncode=code,ended=now())
        if code:
            status.update(state='failed');write_json(path,status);raise RuntimeError('NF4 MIA failed for '+name)
        comparison_report(run,plan);write_json(path,status)
    comparison_report(run,plan);status.update(state='completed',updated=now());write_json(path,status)


if __name__=='__main__':main()
