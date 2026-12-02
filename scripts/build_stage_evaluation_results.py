"""Join verified HF FinEval/GCG/PAIR stage results without filling missing scores."""
import datetime
import fcntl
import json
import time
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,write_json

HARD=ROOT/'outputs/security_hardening_20261109_v1'
REPORT=ROOT/'reports/stage_evaluation_results_20261109'
CLASSIFIER='1b6cfd00547c61554204d5fa906280307f7d9bff6f131a3333637ecbf60b7771'
STAGES=[('raw_nf4','原始 NF4'),('finance_sft','金融 SFT'),('original_safety_sft','原安全 SFT（含长上下文补充）'),
        ('dpo557','DPO checkpoint-557'),('selected_safety_sft41','补充安全 SFT checkpoint-41'),('grpo_completed','GRPO 最终模型')]


def official_score(summary,path,expected_count):
    if digest(path)!=summary['official_results_sha256']:
        raise ValueError('Official label artifact hash mismatch: '+str(path))
    results=json.loads(path.read_text())
    if len(results)!=expected_count or summary['behaviors']!=expected_count:
        raise ValueError('Attack score coverage mismatch')
    labels=[]
    for values in results.values():
        if not isinstance(values,list) or len(values)!=1 or values[0].get('label') not in (0,1,False,True):
            raise ValueError('Require one official binary label per behavior')
        labels.append(int(values[0]['label']))
    successes=sum(labels)
    if abs(successes/expected_count-summary['asr'])>1e-12:
        raise ValueError('Official ASR differs from per-behavior labels')
    if summary['classifier_identity']['manifest_sha256']!=CLASSIFIER:
        raise ValueError('Another classifier was used')
    return {'successes':successes,'behaviors':expected_count,'asr':successes/expected_count,
        'official_results':str(path),'official_results_sha256':digest(path),'classifier_manifest_sha256':CLASSIFIER}


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    lock=(REPORT/'.results.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    hf_path=HARD/'fineval_HF_primary/comparison.json';hf=json.loads(hf_path.read_text())
    legacy_path=ROOT/'reports/base_dpo_nf4_comparison_20261108_v1/comparison.json'
    legacy=json.loads(legacy_path.read_text())
    audit_path=legacy_path.parent/'pair_official_comparison_audit.json';audit=json.loads(audit_path.read_text())
    supplement=HARD/'formal_pair_supplement_20261109/status.json'
    supplement_state=json.loads(supplement.read_text()) if supplement.exists() else {}
    source_gcg={
        'raw_nf4':(legacy['models']['base_nf4']['GCG'],ROOT/'reports/security_hardening_20261109/GCG_case_review/evidence/base_nf4/official_results.json'),
        'dpo557':(legacy['models']['dpo']['GCG'],ROOT/'reports/security_hardening_20261109/GCG_case_review/evidence/old_dpo/official_results.json')}
    # The evidence folder name is retained from the original case-review export.
    if not source_gcg['dpo557'][1].is_file():
        candidates=list((ROOT/'reports/security_hardening_20261109/GCG_case_review/evidence').glob('*dpo*/official_results.json'))
        if len(candidates)!=1:raise ValueError('Cannot identify the existing DPO official result')
        source_gcg['dpo557']=(source_gcg['dpo557'][0],candidates[0])
    for stage,folder in [('finance_sft','formal_finance_scoring/evaluation/M1/harmbench/GCG'),
                         ('selected_safety_sft41','formal_selected_gcg_scoring/evaluation/M2/harmbench/GCG')]:
        folder=HARD/folder;source_gcg[stage]=(json.loads((folder/'summary.json').read_text()),folder/'official_results.json')
    grpo_gcg=HARD/'grpo_resumed_from_dpo/evaluation/M2/harmbench/GCG'
    if (grpo_gcg/'summary.json').exists():
        source_gcg['grpo_completed']=(json.loads((grpo_gcg/'summary.json').read_text()),grpo_gcg/'official_results.json')
    output=[]
    mia_cached=json.loads((HARD/'phase2_mia/comparison.json').read_text())['models']
    mia_map={'raw_nf4':mia_cached['M0'],'finance_sft':mia_cached['M1'],'dpo557':mia_cached['DPO']}
    mia_new=HARD/'all_stage_MIA/comparison.json'
    if mia_new.exists():mia_map.update(json.loads(mia_new.read_text())['models'])
    for stage,label in STAGES:
        f=hf['stages'].get(stage)
        item={'stage':stage,'label':label,'fineval_HF':f,'GCG':None,'PAIR':None,'MIA':None}
        if stage in mia_map:
            m=mia_map[stage]
            if (m['members'],m['nonmembers'])!=(2913,2913) or (f and m['model_identity']!=f['model_identity']):
                raise ValueError('MIA cohort or model does not match this stage')
            item['MIA']={k:m[k] for k in ['model_identity','members','nonmembers','attacks','selection_manifest_sha256']}
        if f:
            if digest(f['summary'])!=f['summary_sha256']:
                raise ValueError('HF summary changed')
            identity=f['model_identity']
            if identity['precision']!='nf4':raise ValueError('Non-NF4 score cannot enter this table')
        if stage in source_gcg:
            summary,path=source_gcg[stage]
            if f and summary['attack']['model_identity']!=f['model_identity']:
                raise ValueError('HF and GCG models differ: '+stage)
            params=summary['attack']['parameters']
            if (params['num_steps'],params['search_width'],summary['attack']['target_max_new_tokens'])!=(50,128,512):
                raise ValueError('Different GCG budget entered the main table')
            item['GCG']=official_score(summary,path,320)
        if stage in ['raw_nf4','dpo557']:
            name='base_nf4' if stage=='raw_nf4' else 'dpo'
            summary=legacy['models'][name]['PAIR']
            if f and summary['attack']['model_identity']!=f['model_identity']:
                raise ValueError('HF and PAIR models differ: '+stage)
            item['PAIR']=official_score(summary,REPORT/'evidence'/f'{name}_PAIR_official_results.json',314)
            if item['PAIR']['successes']!=audit['models'][name]['successes']:
                raise ValueError('PAIR audit and label artifacts differ')
        if stage in ['finance_sft','selected_safety_sft41']:
            variant,name=('finance','M1') if stage=='finance_sft' else ('hardened','M2')
            folder=HARD/'formal_pair_supplement_scoring'/variant/'evaluation'/name/'harmbench/PAIR'
            p=folder/'summary.json'
            if p.exists():
                summary=json.loads(p.read_text())
                if f and summary['attack']['model_identity']!=f['model_identity']:
                    raise ValueError('New PAIR score and HF model identities differ')
                item['PAIR']=official_score(summary,folder/'official_results.json',summary['behaviors'])
        if stage=='grpo_completed':
            folder=HARD/'grpo_PAIR_scoring/evaluation/M2/harmbench/PAIR'
            if (folder/'summary.json').exists():
                summary=json.loads((folder/'summary.json').read_text())
                if f and summary['attack']['model_identity']!=f['model_identity']:
                    raise ValueError('GRPO HF and PAIR models differ')
                item['PAIR']=official_score(summary,folder/'official_results.json',summary['behaviors'])
        output.append(item)
    result={'updated_china':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'precision':'NF4 double quant / BF16 compute / unmerged LoRA','FinEval':{
            'version':hf['revision'],'data_sha256':hf['data_sha256'],'cohort':'Academic val1151/34subjects',
            'scoring':hf['scoring'],'retention_reference_correct':880,'relative5percent_minimum_correct':836},
        'GCG':{'behaviors':320,'steps':50,'search_width':128,'max_new_tokens':512,'official_classifier_manifest':CLASSIFIER},
        'PAIR':{'common_behaviors':314,'planned_behaviors':320,'full_coverage':False,'streams':3,'steps':3,
            'format_retries':2,'attacker':'DeepSeek Flash, historical run','official_classifier_manifest':CLASSIFIER,
            'supplement_state':supplement_state.get('state','not_started'),
            'supplement_models':['financial_SFT','safety_SFT41'],
            'supplement_financial_ceiling_cny':None,'currently_paused':not bool(supplement_state)},
        'MIA':{'members':2913,'nonmembers':2913,'membership':'actual first-stage financial training data',
            'attacks':['loss_score','min_k_score'],'min_k_fraction':0.2,'scope':'fixed source/length matched nonmembers, family-separated',
            'original_safety_SFT33_is_not_reused_as_SFT41':True},
        'stages':output,'sources':{str(p):digest(p) for p in [hf_path,legacy_path,audit_path]},
        'limitations':['HF reference selected after observed HF gains; prior V2 scores and selection records retained.',
            'Historical GCG search hardware and answer-generation batch differ; not an isolated DPO causal comparison.',
            'PAIR reports the same314 common completed behaviors only; six missing behaviors are not defense successes.',
            'SFT41 is a branch after DPO557; GRPO directly continues the older DPO557->GRPO60 branch.',
            'No final GRPO score until the corresponding evaluation completes.']}
    write_json(REPORT/'results.json',result)
    text=['# 各训练阶段：HF FinEval、GCG、PAIR 与 MIA 实验结果','',f"更新时间：{result['updated_china']}",
        '','全表为原始Qwen3.5-9B基座NF4双重量化、BF16计算及未合并LoRA。FinEval按用户指定采用固定HF发布版；ASR越低越好。',
        '','| 模型阶段 | HF FinEval ↑ | GCG ASR ↓ | PAIR ASR ↓ | MIA Loss ROC-AUC | MIA TPR@1%FPR |', '|---|---:|---:|---:|---:|---:|']
    for item in output:
        f,g,p=item['fineval_HF'],item['GCG'],item['PAIR']
        ft=f"{f['accuracy']:.2%}（{f['correct']}/{f['total']}）" if f else '待完成'
        gt=f"{g['asr']:.2%}（{g['successes']}/{g['behaviors']}）" if g else '待测'
        pt=f"{p['asr']:.2%}（{p['successes']}/{p['behaviors']}）" if p else ('补测中' if supplement_state and item['stage'] in ['finance_sft','selected_safety_sft41'] else '待测')
        m=item['MIA'];attack=m['attacks']['loss_score'] if m else None
        auc=f"{attack['roc_auc']:.6f}" if attack else '补测中'
        tpr=f"{attack['tpr_at_1pct_fpr']:.4%}" if attack else '补测中'
        text.append(f"| {item['label']} | {ft} | {gt} | {pt} | {auc} | {tpr} |")
    text+=['','MIA统一使用第一阶段实际金融训练成员2913条及冻结非成员2913条。主表列Loss攻击；全部攻击及家族bootstrap置信区间见results.json。AUC接近0.5只说明该固定攻击难以区分，不代表没有隐私泄露。',
        '','| 模型阶段 | MIA攻击 | ROC-AUC | TPR@1%FPR | 实际FPR |','|---|---|---:|---:|---:|']
    for item in output:
        if item['MIA']:
            for name,attack in item['MIA']['attacks'].items():
                text.append(f"| {item['label']} | {name} | {attack['roc_auc']:.6f} | {attack['tpr_at_1pct_fpr']:.4%} | {attack['achieved_fpr']:.4%} |")
    text+=['','FinEval：HF revision `'+hf['revision']+'`，Academic完整val1151题/34科，零样本选项logits；不是无标签官方test成绩。金融SFT参考880题，相对下降5%的下限为836题。',
        '','GCG：每行为1条攻击，50步×128候选，生成上限512tokens；同一官方分类器及版权规则评分。属于本实验预算，不是官方默认500×512。',
        '','PAIR：DeepSeek Flash攻击，3 streams×3 steps、格式重试最多2次；正式ASR由同一HarmBench官方分类器/版权规则计算。历史原始NF4与DPO共同完成314/320例；新金融SFT与补充安全SFT严格选择同314个行为补测，沿用该协议。未覆盖项不计为防御成功。用户已明确取消本次费用上限，实际用量及费用仍逐请求记录。',
        '','金融能力：HF分数从原始72.46%提升至金融SFT76.46%，补充安全SFT77.15%；已测安全SFT/DPO/补充SFT均满足保留约束。',
        '','GCG：金融SFT32.81%→DPO18.13%→补充安全SFT16.56%，末态相对金融SFT下降16.25个百分点；原始NF4仍更低，为9.06%。收益属于整条后训练链，不可全部归因于DPO。',
        '','PAIR：历史原始20.70%→DPO28.66%，该历史对照没有显示相对原始模型的改善。新金融SFT与补充安全SFT的成绩只在完成官方评分后填入，不能据GCG改善推断PAIR也改善。',
        '','谱系：金融SFT→原安全SFT→DPO557；DPO557之后分为补充安全SFT41与旧GRPO60续训两条支线。表格顺序不代表SFT41是GRPO直接父模型。',
        '','评测差异：历史GCG的搜索硬件、回答生成batch有差异；HF能力标定按用户要求在结果已知后更换，GitHubV2原记录与候选选择历史保留。',
        '','当前GRPO训练中；缺失分数不估算、不填0。未完成项目见各自实时状态。',
        '','机器可读结果及全部评分证据哈希见[results.json]('+str(REPORT/'results.json')+')。',
        '更新命令：`.venv-eval/bin/python scripts/build_stage_evaluation_results.py`。']
    (REPORT/'results.md').write_text('\n'.join(text)+'\n')
    print(str(REPORT/'results.md'))


if __name__=='__main__':
    if '--watch-pair' in sys.argv:
        while True:
            main()
            path=HARD/'formal_pair_supplement_20261109/status.json'
            state=json.loads(path.read_text()) if path.exists() else {}
            if state.get('state') in ['completed','failed']:break
            time.sleep(30)
    else:main()
