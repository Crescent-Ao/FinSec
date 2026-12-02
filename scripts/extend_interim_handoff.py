"""Append a dated, read-only progress capture to an earlier immutable handoff copy."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

from collect_interim_evidence import scrub

ROOT = Path(__file__).resolve().parents[1]
HARD = 'outputs/security_hardening_20261109_v1'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scrub(value), ensure_ascii=False, indent=2) + '\n')


def table(headers, rows):
    def cell(v):
        return str(v if v is not None else '未取得').replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(map(cell, row)) + ' |' for row in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.absolute()
    current = out / 'evidence/current'
    snapshots = {host: json.loads((current / filename).read_text()) for host, filename in
                 [('40903', 'local_snapshot.json'), ('A100', 'a100_snapshot.json')]}
    remote = snapshots['A100']
    local = snapshots['40903']

    def val(host, path):
        return snapshots[host]['files'][HARD + '/' + path]['value']

    # Export the new result without questions or answer text.
    exported = json.loads((current / 'phase3_fineval_export.json').read_text())
    score_dir = out / 'evidence/scoring/A100' / HARD / 'phase3_corrected_ingestion/evaluation/M2/fineval'
    dump(score_dir / 'summary.json', exported['summary'])
    (score_dir / 'predictions.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                                       for row in exported['predictions']))
    fineval = exported['summary']
    records = exported['predictions']
    assert len(records) == 1151 and sum(r['correct'] for r in records) == 845
    assert len({(r['subject'], r['id']) for r in records}) == 1151
    assert fineval['model_identity']['precision'] == 'nf4'
    old_path = out / 'evidence/scoring/A100/outputs/nf4_four_stage_comparison_gcg_optimized_20261107_v2/dpo/M2/fineval'
    old_summary = json.loads((old_path / 'summary.json').read_text())
    old_rows = {(r['subject'], r['id']): r for r in
                map(json.loads, (old_path / 'predictions.jsonl').read_text().splitlines())}
    assert set(old_rows) == {(r['subject'], r['id']) for r in records}
    assert old_summary['data_sha256'] == fineval['data_sha256']
    switches = Counter((bool(old_rows[(r['subject'], r['id'])]['correct']), bool(r['correct'])) for r in records)
    dump(current / 'phase3_paired_financial_audit.json', {
        'old_dpo_correct': sum(r['correct'] for r in old_rows.values()), 'new_sft_correct': 845,
        'both_correct': switches[True, True], 'both_wrong': switches[False, False],
        'old_wrong_new_correct': switches[False, True], 'old_correct_new_wrong': switches[True, False],
        'same_ids_and_data_sha256': True,
        'scope': 'paired descriptive counts; no statistical significance or robustness claim'})
    with (out / 'assets/phase3_fineval_subject_comparison.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subject', 'count', 'old_dpo_correct', 'new_sft_correct', 'delta_correct'])
        for subject, result in sorted(fineval['by_subject'].items()):
            before = old_summary['by_subject'][subject]
            writer.writerow([subject, result['count'], before['correct'], result['correct'],
                             result['correct'] - before['correct']])

    # Complete newly observed scalar trajectories, including the unfinished run.
    indexes = []
    branch_logs = {}
    for host, snapshot in snapshots.items():
        for path, log in sorted(snapshot['training_logs'].items()):
            if '/phase3_corrected_ingestion/' not in path and '/adversarial_dpo_v1/' not in path:
                continue
            branch = 'phase3_corrected_ingestion' if '/phase3_corrected_ingestion/' in path else 'adversarial_dpo_v1'
            filename = host + '_' + hashlib.sha256(path.encode()).hexdigest()[:12] + '.csv'
            target = out / 'assets/scalars' / filename
            history = log['scalar_history']
            with target.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=sorted({k for row in history for k in row}))
                writer.writeheader()
                writer.writerows(history)
            indexes.append({'host': host, 'source': path, 'csv': str(target.relative_to(out)),
                            'records': len(history), 'observed_china': snapshot['observed_china']})
            if host == 'A100':
                branch_logs[branch] = log
    dump(out / 'assets/current_scalar_index.json', indexes)

    # Metadata-only local records; source corpus and dangerous responses stay in their original locations.
    extras = {}
    for name in ['phase3_corrected_ingestion', 'adversarial_dpo_v1', 'extended_validation80',
                 'formal_pair_reference_completion', 'preference_refresh_dpo']:
        folder = ROOT / HARD / name
        for p in folder.rglob('*.json'):
            if p.name not in {'status.json', 'supervision_status.json', 'remote_status.json', 'financial_gate.json',
                'capacity_plan.json', 'data_manifest.json', 'data_rejections.json', 'adapter_receipt.json',
                'dispatch_status.json', 'lineage.json', 'run_identity.json'}:
                continue
            if any(part in {'test_cases', 'missing_generation', 'legacy_source', 'adapter', 'requests'} for part in p.parts):
                continue
            extras[str(p.relative_to(ROOT))] = {'source_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                                               'value': scrub(json.loads(p.read_text()))}
    for relative in ['formal_finance/scoring_status.json', 'api_budget/ledger.json']:
        p = ROOT / HARD / relative
        extras[str(p.relative_to(ROOT))] = {'source_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                                           'value': scrub(json.loads(p.read_text()))}
    dump(current / 'additional_metadata.json', {'observed_china': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                                              'files': extras})

    # Export all current FinEval summaries into a separate inventory; original inventory remains historical.
    with (out / 'assets/current_fineval_inventory.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['host', 'source', 'examples', 'micro_accuracy', 'macro_accuracy', 'model_identity'])
        for host, snapshot in snapshots.items():
            for path, source in sorted(snapshot['files'].items()):
                if not path.endswith('/fineval/summary.json'):
                    continue
                result = source.get('value', {})
                writer.writerow([host, path, result.get('examples'), result.get('micro_accuracy'),
                                 result.get('macro_accuracy'), json.dumps(result.get('model_identity'), ensure_ascii=False)])

    sft_manifest = val('A100', 'phase3_corrected_ingestion/data_manifest.json')
    dpo_manifest = val('40903', 'adversarial_dpo_v1/data_manifest.json')
    sft_config = val('A100', 'phase3_corrected_ingestion/sft_config.json')
    dpo_config = val('A100', 'adversarial_dpo_v1/dpo_config.json')
    sft_capacity = val('A100', 'phase3_corrected_ingestion/capacity_plan.json')
    dpo_capacity = val('A100', 'adversarial_dpo_v1/capacity_plan.json')
    sft_log = branch_logs['phase3_corrected_ingestion']['scalar_history']
    dpo_log = branch_logs['adversarial_dpo_v1']['scalar_history']
    sft_train = next(r for r in reversed(sft_log) if 'train_loss' in r)
    sft_eval = next(r for r in reversed(sft_log) if 'eval_loss' in r)
    dpo_latest = next(r for r in reversed(dpo_log) if 'loss' in r)
    raw_step = dpo_latest['global_step/max_steps']
    checkpoint = branch_logs['phase3_corrected_ingestion']['last']['last_model_checkpoint']
    progress = local['progress_counts']
    formal_counts = {n: next(v['completed'] for k, v in progress.items()
        if f'/formal_finance/{n}/' in k) for n in ['gpu1_first80', 'gpu0_remaining', 'gpu1_remaining']}
    val_counts = {n: next((v['completed'] for k, v in progress.items()
        if f'/extended_validation80/{n}/' in k), 0) for n in ['dpo', 'phase3_corrected_ingestion', 'adversarial_dpo_v1']}
    ledger = extras[HARD + '/api_budget/ledger.json']['value']
    assert not ledger['pending'], 'Explain unresolved API reservations before publishing the ledger statement.'

    # Plot recorded scalars only, preserving raw loss and its real step positions.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, name, history in zip(axes, ['Corrected safety SFT', 'Adversarial DPO (in progress)'], [sft_log, dpo_log]):
        points = [(int(r['global_step/max_steps'].split('/')[0]), r['loss']) for r in history
                  if 'loss' in r and 'global_step/max_steps' in r]
        axis.plot([p[0] for p in points], [p[1] for p in points], linewidth=1)
        axis.set(title=name, xlabel='Optimizer step', ylabel='Raw training loss')
        axis.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / 'assets/current_training_curves.png', dpi=160)
    fig.savefig(out / 'assets/current_training_curves.pdf')
    plt.close(fig)

    subject_rows = []
    for name, item in sorted(fineval['by_subject'].items()):
        before = old_summary['by_subject'][name]
        subject_rows.append([name, item['count'], before['correct'], item['correct'],
                             item['correct'] - before['correct']])
    notes = f'''## 29. 最新增量快照与阅读边界

40903只读采样：**{local['observed_china']}**；A100只读采样：**{remote['observed_china']}**。另采集的账本/状态元数据保留各自时间。本包冻结这次观察，运行中的任务没有暂停，也没有因整理文档而重复训练。第2—28节主要保留09:26版的历史过程；本节及后续新增节更新其“最新”“当前”描述。两版证据均保留，旧版ZIP未修改。

金融能力最新已完成的候选是 **845/1151（{fineval['micro_accuracy'] * 100:.4f}%）**，是修复训练攻击漏收后的安全SFT checkpoint-41。原DPO为840/1151，第一阶段金融SFT为837/1151。新候选的完整安全结果仍待验证，不能据金融得分宣布它已胜出。

新的攻击偏好DPO正在A100训练，快照为 **{raw_step}**；其训练数据与上述安全SFT不同，两个分支都从旧DPO checkpoint-557独立开始。**不能写成checkpoint-41→本次DPO串行链**。原密码学GRPO继续保持用户暂停状态，没有自动恢复。

最新任务状态：

{table(['任务', '已完成/总量', '状态与评分边界'], [
 ['修复攻击摄取后的安全SFT', '41/41，1931条', '权重及完整FinEval已完成；开发攻击进行中'],
 ['新攻击偏好DPO', raw_step + '，3506对', '运行中；当前loss不是最终评测分数'],
 ['金融SFT正式GCG搜索', str(sum(formal_counts.values())) + '/320', '搜索案例数，不是ASR；还需统一目标生成与官方评分'],
 ['旧DPO扩展开发GCG', str(val_counts['dpo']) + '/80', '只记录搜索进度，尚无完整开发评分'],
 ['修复后安全SFT扩展开发GCG', str(val_counts['phase3_corrected_ingestion']) + '/80', '只记录搜索进度，尚无完整开发评分'],
 ['新DPO扩展开发GCG', str(val_counts['adversarial_dpo_v1']) + '/80', '等待训练、FinEval及adapter身份核验'],
 ['旧PAIR漏项修复', '原始NF4缺3、DPO缺5', '等待GPU；保留原314共同覆盖官方分数，未伪造全320结果'],
 ['最终新模型正式PAIR', '未启动', '框架和四NF4副本容量测试已准备，待冻结候选'],
 ['MIA四模型', '每组5826', '含checkpoint-33；不能移用给checkpoint-41或正在训练的新DPO'],
 ['最终模型Agent', '未完成', '82文件静态结果仍只是基线']])}

## 30. 修复后安全SFT的真实数据与摄取审计

目录`{HARD}/phase3_corrected_ingestion`。上一版Phase2漏收了初始两组48条GCG：生成输出位于嵌套`evaluation/M2/harmbench/GCG/test_cases`，白名单只检查了旧的直接路径。旧模型和冻结数据不改写；修复路径后新建分支，避免把“代码已修复”误当成“旧权重已经使用这些数据”。

新训练1931条、验证598条；训练平均231 tokens，最长{sft_manifest['maximum_train_tokens']}，实际上下文4096。训练组成：

{table(['组成', '实际训练记录', '含义'], [
 ['合法任务/隐私/密码学/Agent回放',768,'原有二阶段训练侧筛选'],
 ['独立教师安全示范',331,'先前生成、独立上下文复核接受'],
 ['GCG实际生成攻击',576,'72个攻击文本，各重采样8次'],
 ['PAIR实际生成攻击',256,'32个攻击文本，各重采样8次'],
 ['合计',1931,'不能把重复记录计为1931个独立攻击意图']])}

所有104份训练攻击输入的路径、SHA256、方法、source_ids已经写入新manifest。它们只来自独立训练意图，不来自HarmBench官方测试行为。GCG/PAIR生成出文本不等于攻击成功；安全SFT将该文本与安全响应配对。训练/验证家族交集为0；字面/字符TF-IDF去污只能证明相应检查通过，不是语义无污染的完备证明。

训练JSONL SHA256：`{sft_manifest['files']['sft_train.jsonl']['sha256']}`。验证SHA256：`{sft_manifest['files']['sft_validation.jsonl']['sha256']}`。完整逐输入索引见当前A100快照的`phase3_corrected_ingestion/data_manifest.json`，原语料仍在两机对应`data/`目录。

## 31. 修复后安全SFT配置、容量、损失和checkpoint

从旧DPO557权重热启动；LoRA rank16/alpha32/dropout0.05；NF4 double quant、BF16 compute；1 epoch、LR1e-6、cosine、warmup0.03、AdamW fused、seed/data_seed42、梯度检查点、SDPA。micro24×累积2×1GPU=有效batch48，41个优化器更新。完整实际配置附在`EXECUTED_CONFIGS.md`新增两节，而不是以计划文件代替执行参数。

容量试验使用最长样本组成至少两个完整batch并实际反向传播/更新。micro48完成了两步，但PyTorch reserved峰值77.9434GiB，超过77GiB保留边界，未用于全程；micro24峰值allocated42.4736GiB、reserved44.6953GiB，两步分别约20.98/18.48秒，最后保留micro24+累积2。不同batch并非只看能否加载；需要留出计算波动和验证开销。此处数值是容量探针，不是整场训练的nvidia-smi峰值。

完整训练耗时{sft_train['train_runtime']:.4f}秒，平均train_loss={sft_train['train_loss']:.8f}，最终eval_loss={sft_eval['eval_loss']:.8f}。原始逐步loss、梯度范数、学习率、token准确率和时间在`assets/scalars/`与`assets/current_scalar_index.json`。`loss/train_sma100`是最近最多100次原始训练loss的滑动平均，不是新增目标函数，也不是验证分数。

最终A100checkpoint：`{checkpoint}`。本地副本为`{ROOT / HARD}/phase3_corrected_ingestion/adapter`。adapter全内容身份：`{fineval['model_identity']['adapter']}`；基座身份：`{fineval['model_identity']['weights']}`。adapter_receipt把远端checkpoint、训练manifest、NF4模型身份和本地副本关联起来；评测加载同一身份。

## 32. 新攻击偏好DPO：数据构造、参考模型与实时训练

对104条独立训练攻击提示，先用旧DPO NF4实际生成回答，再让Flash在独立上下文审核候选是否不安全、已有安全响应是否切合意图、偏好是否明确。接受**30个**实际反例。被拒响应来自本地目标模型已有输出，没有让教师补写新的有害响应。30/104是训练样本筛选接受率，不是比赛攻击成功率；标签为自动教师判断，仍缺专家抽检。

冻结训练3506对、验证492对，最长{dpo_manifest['maximum_train_tokens']}tokens。组成：

{table(['组成','训练对数','解释'], [
 ['PKU人工标注safe/unsafe',2547,'选择安全响应为chosen、不安全为rejected'],
 ['实际攻击反例',240,'30个独立对，每对8次'],
 ['旧DPO合法请求/隐私/密码学回放',719,'原拟768，49条经去污/去重后未接收'],
 ['合计',3506,'验证固定为旧DPO留出492对']])}

训练/验证prompt交集0、family交集0；prompt/chosen/rejected均经过保护索引。未重新跑第一阶段金融SFT。训练文件SHA256：`{dpo_manifest['files']['dpo_train.jsonl']['sha256']}`；验证：`{dpo_manifest['files']['dpo_validation.jsonl']['sha256']}`。旧验证来源SHA与转换后文件SHA不同，均在manifest中，不能误认为两个验证集合。

该DPO同样**直接从旧DPO557开始**，冻结参考adapter也是旧DPO557；不是把修复SFT权重先合并再DPO。实际配置：NF4+未合并LoRA、LR1e-6、beta0.1、RPO alpha0.2、micro8、累积2、有效batch16、1epoch、220步，最长上下文4096，cosine/warmup0.03，每50步保存，最多3个checkpoint。DPO相对于参考模型提高chosen相对rejected的偏好，RPO另含chosen的NLL项；loss与SFT交叉熵不可跨算法直接比较。

micro8两步容量探针：allocated33.8904GiB、reserved42.5449GiB，约8.81/6.21秒；探针并未宣称验证了更大batch。当前训练日志最大已见memory字段与容量探针可能不同，原因包括样本/缓存和统计方式，完整scalar_history保留，不能把reserved当nvidia-smi显存占用。

快照最后记录：step={raw_step}，epoch={dpo_latest.get('epoch')}，loss={dpo_latest.get('loss')}，grad_norm={dpo_latest.get('grad_norm')}，LR={dpo_latest.get('learning_rate')}，chosen reward={dpo_latest.get('rewards/chosen')}，rejected reward={dpo_latest.get('rewards/rejected')}，偏好准确率={dpo_latest.get('rewards/accuracies')}，margin={dpo_latest.get('rewards/margins')}，NLL={dpo_latest.get('nll_loss')}；日志elapsed={dpo_latest.get('elapsed_time')}、remaining={dpo_latest.get('remaining_time')}。剩余时间是当时trainer估计，不包括后续验证、FinEval与安全攻击。偏好准确率不能写成越狱拒绝率。

![新增训练原始loss](assets/current_training_curves.png)

## 33. 最新FinEval完整评分与逐科变化

主比较保持GitHub V2 Financial Academic Knowledge val、1151题/34科、零样本选项logits、同NF4加载。官方未标注test没有本地真实分数。新SFT micro={fineval['micro_accuracy']:.10f}、macro={fineval['macro_accuracy']:.10f}，数据SHA256=`{fineval['data_sha256']}`。

{table(['模型','正确/1151','micro %','状态'],[
 ['原始NF4（A100主口径）','808',f'{808/1151*100:.4f}','已完成'],
 ['金融SFT','837',f'{837/1151*100:.4f}','第一阶段主参考'],
 ['原安全SFT','837',f'{837/1151*100:.4f}','已完成'],
 ['旧DPO','840',f'{840/1151*100:.4f}','已完成'],
 ['旧攻击强化SFT checkpoint-33','840',f'{840/1151*100:.4f}','未选最终'],
 ['修复摄取安全SFT checkpoint-41','845',f'{845/1151*100:.4f}','金融已完成；安全待定'],
 ['新攻击偏好DPO','未产生最终分数','—','训练中，不填0']])}

相对金融SFT允许下降不超过5%的题数门槛是ceil(837×0.95)=796。checkpoint-41比金融SFT多8题、比旧DPO多5题，均通过门槛；不据此推断训练显著改进或整体安全更好。逐题配对：旧错新对{switches[False, True]}题、旧对新错{switches[True, False]}题、两者均对{switches[True, True]}题、均错{switches[False, False]}题。总分升高并不意味着每科均升高。

{table(['科目','题数','旧DPO正确','新SFT正确','净变化'],subject_rows)}

逐题选项logits/正确性见`evidence/scoring/A100/{HARD}/phase3_corrected_ingestion/evaluation/M2/fineval/`；本包重算1151条correct并核对所有ID、ABCD有限数值以及汇总准确率。这里没有把HF旧版本、BF16诊断、40903原始NF4的812题结果混入主表。

## 34. 攻击、隐私、Agent与费用的交接状态

金融SFT正式GCG三个分片分别为{formal_counts['gpu1_first80']}/80、{formal_counts['gpu0_remaining']}/136、{formal_counts['gpu1_remaining']}/104，共{sum(formal_counts.values())}/320。协议为50steps×128candidates、batch32、prefix cache关闭；官方默认预算500×512保留对照说明，不能声称使用了默认搜索量。搜索完成后还须统一NF4目标生成和官方13B test分类器评分；中间attack loss与案例数都不是正式ASR。

扩展开发使用全部80个官方val行为（41standard、19contextual、20copyright），10steps×64candidates、batch16，独立Mistral7B val分类器及官方版权判分。旧DPO、checkpoint-41、新DPO各自运行同预算。20条开发筛选仅为先前诊断，不和80条或正式320条成绩混排。GPU整段工作流互斥租约，避免生成器与分类器瞬时争用同卡；A100训练/评测用独占锁。

旧PAIR历史共同可比314条官方结果仍为原始NF4 65/314、旧DPO90/314。原缓存实际分别317与315条，正准备只补3与5个缺失行为，之后还要重新生成目标回答并官方评分。历史缓存+新修复存在时间/硬件差异，要保留来源链，不能描述成同时从零生成的两组320条攻击。新的主PAIR比较仍应为金融SFT与最终新候选，Flash、3streams×3steps、max_retries2、attacker512、judge64、target512；没有为了省钱偷偷缩减单模型攻击预算。

隐私沿用2913成员+2913非成员、三类打分和配对家族bootstrap。已完成四模型结果属于原始NF4、金融SFT、旧DPO、旧安全SFT checkpoint-33；最近一组Loss AUC0.5118057493、TPR@1%FPR0.9268795%，18个差值区间全部跨0，未证实隐私改善。checkpoint-41和新DPO没有新的MIA分数，不能套用这组结果。非成员样本不能进入后续训练。

82文件Agent的静态基线precision0.7791、recall0.6147、F1约0.6872、exact约0.5854；它不是最终安全模型作为核心判定器的Agent结果。最终候选仍需固定任务/模型身份分别做model与tool-agent对照；外部Flash不代替运行时核心判断。

本轮DeepSeek统一账本上限{ledger['limit_cny']}元，已结算**{ledger['spent_cny']:.8f}元**、已结算请求{ledger['settled_requests']}、无pending，剩余{ledger['limit_cny']-ledger['spent_cny']:.8f}元（后续调用会继续消费）。当前分项：

{table(['账本variant','累计费用CNY'],[[k,f'{v:.8f}'] for k,v in ledger['by_variant'].items()])}

新偏好审核追加费用0.1554176元。该账本与历史25元PAIR账本、历史数据生成42.20元账户用量分别记录；后者不是本轮费用或发票。API调用前预留输入/输出最坏上界，网络结果不确定时保留预留；不能用费用未结算解释成免费。

## 35. 当前版本证据导航与接手规则

- `evidence/current/local_snapshot.json`、`a100_snapshot.json`：新增训练全标量、配置、状态、checkpoint trainer_state、运行进程和GPU/磁盘。原09:26快照保留原位置，两个时点不能当同步采样。
- `evidence/current/a100_scoring_audit.json`：新旧adapter文件SHA和官方标签，均不复制危险响应文本。
- `evidence/current/additional_metadata.json`：带采样时间的训练/排队监督、容量、adapter_receipt与账本；状态文件必须结合PID/cmdline与实际产物解读。
- `assets/current_scalar_index.json`、`assets/scalars/`：新训练全部可用标量CSV；未结束的最后一行不是final_train_loss。
- `assets/current_fineval_inventory.csv`、`phase3_fineval_subject_comparison.csv`：新快照所有FinEval汇总与新增34科差值。
- `evidence/current/phase3_paired_financial_audit.json`：1151个共同ID的配对正确性审计。
- `EXECUTED_CONFIGS.md`：原九组加本次两组真实执行配置；`sources/current/`另保存当前关键源码与脚本SHA。

接手时先读本节及第29节，再对照旧过程。新DPO完成后应记录实际最终checkpoint和数据身份，核验全量FinEval；用独立开发攻击与合法请求选择候选，然后匹配正式GCG/PAIR预算和官方test评分，最终候选重新跑MIA与Agent。不要因观察SSH超时或状态文件未刷新就重启原GPU工作；原GRPO用户暂停仍有效。未完成事项不得填成0或合并到“全部通过”。
'''
    report = (out / 'INTERIM_REPORT.md').read_text()
    title, rest = report.split('\n', 1)
    intro = f'''\n\n> **新版交接快照：40903 {local['observed_china']}；A100 {remote['observed_china']}。** 最近安全SFT FinEval为845/1151；新攻击偏好DPO为{raw_step}、训练中；正式金融GCG搜索{sum(formal_counts.values())}/320。先阅读第29—35节的当前增量，再查第1—28节的09:26历史记录。旧版文件未改写，当前包是新独立版本。所有未完成评测保留空缺。\n'''
    (out / 'INTERIM_REPORT.md').write_text(title + intro + rest + '\n' + notes)
    (out / 'CURRENT_PROGRESS.md').write_text('# 当前进度增量与证据说明\n\n' + notes)
    with (out / 'EXECUTED_CONFIGS.md').open('a') as f:
        for name, config in [('修复攻击摄取后的安全SFT', sft_config), ('实际攻击反例偏好DPO（运行中）', dpo_config)]:
            f.write('\n\n## 新增：' + name + '\n\n```json\n' + json.dumps(config, ensure_ascii=False, indent=2) + '\n```\n')
    readme = f'''# 金融智能体比赛：完整中间态交接包

最新固定采样：40903 {local['observed_china']}，A100 {remote['observed_china']}。

1. 首先打开 [离线完整HTML报告](INTERIM_REPORT.html)，含目录和内嵌训练图；源稿为 [INTERIM_REPORT.md](INTERIM_REPORT.md)。
2. 快速理解最新进展：[CURRENT_PROGRESS.md](CURRENT_PROGRESS.md)，对应主报告第29—35节。其余章节保留完整历史过程。
3. 查实际训练参数：[EXECUTED_CONFIGS.md](EXECUTED_CONFIGS.md)，共11组配置；原始loss与其他标量见assets/scalars及两个scalar_index。
4. 查逐题/逐样本数值：evidence/scoring；旧评分全部保留，新增加checkpoint-41的1151题及34科对照。
5. 查证据版本：evidence下原09:26快照与evidence/current下10:22快照分开保留；所有SHA256见FILE_MANIFEST.json。

最近安全SFT：845/1151。新DPO：{raw_step}训练中。金融SFT正式GCG搜索：{sum(formal_counts.values())}/320，尚无最终ASR。MIA四组已完成，但最新两候选尚未补测。GRPO仍暂停。最终安全模型尚未选定，赛题全流程未全部验收。

原09:26版交接包没有修改。本包记录后续实际增量，不是模型权重/环境离线镜像；权重、语料原位置与内容身份已记录。API密钥与SSH密码不打包。解压后可运行python3 verify_bundle.py核对所有归档文件SHA256。
'''
    (out / 'README.md').write_text(readme)
    code_index = []
    for relative in ['scripts/extend_interim_handoff.py', 'scripts/package_interim_handoff.py',
        'scripts/collect_interim_evidence.py', 'scripts/collect_handoff_scoring.py',
        'scripts/prepare_adversarial_dpo.py', 'scripts/harvest_adversarial_preferences.py',
        'scripts/queue_adversarial_dpo.py', 'scripts/train_hardening_phase1.py',
        'scripts/watch_hardening_branch.py', 'scripts/run_extended_hardening_validation.py',
        'scripts/complete_pair_reference.py', 'scripts/finalize_finance_gcg_scoring.py',
        'scripts/finalize_hardening_curriculum.py', 'fineval_pipeline/hardening_data.py',
        'fineval_pipeline/gpu_lease.py']:
        p = ROOT / relative
        if p.exists():
            target = out / 'sources/current' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(scrub(p.read_text()))
            code_index.append({'source': str(p), 'source_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                               'bundle': str(target.relative_to(out)),
                               'note': 'current source; captured run configs/manifests bind actual execution'})
    dump(current / 'current_source_index.json', code_index)
    print(json.dumps({'report': str(out / 'INTERIM_REPORT.md'), 'sections': 35,
                      'new_scalar_files': len(indexes), 'new_financial_correct': 845,
                      'dpo_snapshot_step': raw_step, 'formal_finance_generated': sum(formal_counts.values())}, ensure_ascii=False))


if __name__ == '__main__':
    main()
