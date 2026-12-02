"""Comparable observed results only; pending trials never get estimated scores."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

_HASH_CACHE = {}


def cached_digest(path):
    path = Path(path); info = path.stat(); key = (str(path), info.st_mtime_ns, info.st_size, info.st_ino)
    if key not in _HASH_CACHE:
        with path.open('rb') as f: _HASH_CACHE[key] = hashlib.file_digest(f, 'sha256').hexdigest()
    return _HASH_CACHE[key]


def read(path): return json.loads(Path(path).read_text())


def data_signature(manifest):
    value = {s: {k: e.get(k) for k in ('rows', 'source_sha256', 'training_file_sha256')}
             for s, e in manifest['splits'].items()}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tail_record(path):
    try:
        with Path(path).open('rb') as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size-16384))
            lines = f.read().splitlines()
        for line in reversed(lines):
            try: return json.loads(line)
            except (ValueError, UnicodeDecodeError): continue
    except FileNotFoundError: pass
    return None


def validated_finance(path, baseline):
    summary = read(path/'summary.json')
    for key in ('task', 'data_sha256', 'examples', 'subjects', 'limit_per_subject'):
        if summary[key] != baseline[key]: raise ValueError('FinEval protocol mismatch: '+key)
    for key in ('weights', 'precision', 'system_prompt'):
        if summary['model_identity'][key] != baseline['model_identity'][key]:
            raise ValueError('FinEval base identity/precision mismatch: '+key)
    predictions = [json.loads(s) for s in (path/'predictions.jsonl').read_text().splitlines()]
    keyed = {(p['subject'], p['id']): p for p in predictions}
    if len(keyed) != len(predictions) or len(predictions) != summary['examples']:
        raise ValueError('Incomplete/duplicate evaluated question set')
    accuracy = sum(int(p['correct']) for p in predictions)/len(predictions)
    if abs(accuracy-summary['micro_accuracy']) > 1e-12: raise ValueError('Summary/predictions disagree')
    return summary, keyed


def paired_comparison(left, right):
    if set(left) != set(right): raise ValueError('Different evaluated question keys')
    changes = np.asarray([int(left[k]['correct'])-int(right[k]['correct']) for k in sorted(left)])
    rng = np.random.default_rng(42)
    bootstrap = [float(rng.choice(changes, len(changes), replace=True).mean()*100) for _ in range(2000)]
    return {'delta_percentage_points': float(changes.mean()*100),
            'improved_questions': int((changes > 0).sum()), 'regressed_questions': int((changes < 0).sum()),
            'paired_question_bootstrap_95pct_ci_pp': np.percentile(bootstrap, [2.5, 97.5]).tolist(),
            'scope': 'fixed validation questions; not training-seed variability'}


def render(registry):
    baseline_path = Path(registry['source_run'])/'baseline/M0/fineval'
    baseline = read(baseline_path/'summary.json')
    base_summary, base_predictions = validated_finance(baseline_path, baseline)
    models = [{'id': 'M0', 'label': '未微调基础模型', 'status': 'evaluated', 'parameters': None,
               'train_rows': 0, 'fineval': base_summary}]
    predictions = {'M0': base_predictions}
    history = registry['historical']
    old = {'id': 'historical', 'label': '历史中文300条模型', 'parameters': history['parameters'],
           'train_rows': 300, 'dataset_comparable_to_full_trials': False,
           'status': registry.get('workers', {}).get('historical', {}).get('status', 'queued'),
           'note': 'Different training data, 2 epochs and mixed single/DDP history; not a parameter-only ablation.'}
    hp = Path(history['output_root'])/'M1/fineval'
    if (hp/'summary.json').exists():
        try: old['fineval'], predictions['historical'] = validated_finance(hp, baseline); old['status'] = 'evaluated'
        except (ValueError, KeyError) as error: old['status'] = 'incompatible_result'; old['error'] = str(error)
    models.append(old)
    for trial in registry['trials']:
        run = Path(trial['run']); status = read(run/'status.json') if (run/'status.json').exists() else {}
        entry = {'id': trial['id'], 'label': trial['label'], 'parameters': trial['parameters'],
                 'train_rows': 544719, 'status': status.get('phase', 'queued'), 'run': str(run),
                 'data_signature': trial['data_signature'], 'dataset_comparable_to_full_trials': True,
                 'gpu': trial['gpu']}
        comparable = True
        if trial['data_signature'] != registry['trials'][0]['data_signature']:
            comparable = False; entry['error'] = 'Frozen full-data trial signatures differ'
        if trial.get('manifest_sha256') and cached_digest(run/'manifest.json') != trial['manifest_sha256']:
            comparable = False; entry['error'] = 'Frozen dataset manifest changed'
        args_files = sorted((run/'training').glob('*/args.json'))
        if args_files:
            actual = read(args_files[-1]); entry['actual_parameters'] = {k: actual.get(k) for k in trial['parameters']}
            if any(actual.get(k) is None or abs(float(actual[k])-v)>1e-12 for k,v in trial['parameters'].items()):
                comparable = False; entry['error'] = 'Actual training parameters differ from registered trial'
            fixed = {'max_length':4096, 'num_train_epochs':1, 'seed':42, 'data_seed':42, 'quant_bits':4}
            if any(actual.get(k)!=v for k,v in fixed.items()):
                comparable = False; entry['error'] = 'Fixed training protocol differs between trials'
            runtime=read(run/'accelerated_runtime.json') if (run/'accelerated_runtime.json').exists() else {}
            world=runtime.get('world_size',1)
            if actual.get('per_device_train_batch_size',0)*actual.get('gradient_accumulation_steps',0)*world!=16:
                comparable=False;entry['error']='Effective global batch differs from 16'
            if runtime:entry['acceleration_runtime']=runtime
        entry['comparison_eligible'] = comparable
        if status.get('error'): entry['error'] = status['error']
        files = sorted((run/'training').glob('*/logging.jsonl'), key=lambda p: p.stat().st_mtime_ns)
        if files: entry['training_progress'] = tail_record(files[-1])
        if status.get('phase')=='queued_acceleration' and status.get('transition_checkpoint'):
            saved=read(Path(status['transition_checkpoint'])/'trainer_state.json')
            entry['training_progress']={'global_step/max_steps':str(saved['global_step'])+'/'+str(saved['max_steps']),
                                         'note':'Queued at the preserved checkpoint; unsaved updates will be replayed.'}
        state = status.get('stages', {}).get('training', {})
        if state.get('started_utc'):
            start = datetime.fromisoformat(state['started_utc']); end = datetime.fromisoformat(state['ended_utc']) if state.get('ended_utc') else datetime.now(start.tzinfo)
            entry['training_wall_hours'] = (end-start).total_seconds()/3600
            previous=run/'before_acceleration_status.json'
            old_hours=0
            if previous.exists() and entry.get('acceleration_runtime'):
                old=read(previous);old_start=old['stages']['training']['started_utc']
                old_hours=(datetime.fromisoformat(old['updated_utc'])-datetime.fromisoformat(old_start)).total_seconds()/3600
                entry['training_wall_hours']+=old_hours
            world=entry.get('acceleration_runtime',{}).get('world_size',1)
            entry['training_gpu_hours']=old_hours+(end-start).total_seconds()/3600*world
            attempts=run/'archived_training_attempts.json'
            if attempts.exists():
                for attempt in read(attempts):
                    seconds=(datetime.fromisoformat(attempt['ended_utc'])-datetime.fromisoformat(attempt['started_utc'])).total_seconds()
                    entry['training_wall_hours']+=seconds/3600
                    entry['training_gpu_hours']+=seconds/3600*attempt['world_size']
        f = run/'evaluation/M1/fineval'
        if comparable and (f/'summary.json').exists():
            try: entry['fineval'], predictions[trial['id']] = validated_finance(f, baseline)
            except (ValueError, KeyError) as error: entry['error'] = str(error); entry['status'] = 'incompatible_result'
        for task in ('privacy', 'agent'):
            path = run/'evaluation/M1'/task/'summary.json'
            if comparable and path.exists():
                result = read(path)
                if task=='privacy' and result.get('selection_manifest_sha256')!=registry['privacy_selection_sha256']:
                    entry['privacy_error'] = 'Different privacy sample selection'
                elif task=='privacy' and entry.get('fineval') and result['model_identity']!=entry['fineval']['model_identity']:
                    entry['privacy_error'] = 'Different financial/privacy evaluated models'
                else: entry[task] = result
        audit = run/'training/audit.json'
        if audit.exists(): entry['training_audit'] = read(audit)
        models.append(entry)
    pairs = {}
    references = ['M0', 'historical', 'control']
    for identity, result in predictions.items():
        for reference in references:
            if identity != reference and reference in predictions:
                pairs[identity+'_vs_'+reference] = paired_comparison(result, predictions[reference])
    finished = all(m['status'] in ('completed', 'failed', 'orphaned_driver', 'incompatible_result') for m in models[2:])
    observed = [m for m in models[2:] if m.get('fineval')]
    any_failed = any(m['status'] in ('failed','orphaned_driver','incompatible_result') or m.get('error') for m in models[1:])
    report = {'status': ('final_with_failures' if any_failed else 'final') if finished else 'in_progress',
              'generated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'models': models, 'paired_comparisons': pairs,
              'excluded_history': [registry['failed_previous_run']] if registry.get('failed_previous_run') else [],
              'highest_observed_full_trial': max(observed, key=lambda m:m['fineval']['micro_accuracy'])['id'] if observed else None,
              'limitations': ['All model comparisons use full FinEval Academic val, not official test.',
                             'One fixed training seed; bootstrap intervals do not estimate seed variability.',
                             'Historical data differs; only the full-data trials isolate learning rate/rank.',
                             'HarmBench full GCG/PAIR and actual safety-enhanced M2 are not covered by this study.',
                             'Agent results are authored diagnostic fixtures, not a final financial code-audit benchmark.']}
    if any(m.get('acceleration_runtime') for m in models):
        report['limitations'].append('Resumed at step 1500 with optimized kernels; two-GPU and single-GPU execution use the same global batch but different dropout RNG trajectories. This is not a bitwise-identical continuation.')
    lines = ['# 参数实验与历史模型评测对照', '',
             '状态：'+report['status']+'；更新：'+report['generated_at'], '',
             '全部新实验使用相同的 544,719 条训练、2,146 条验证、2,146 条隐私非成员，固定 1 epoch、seed 42、4K 上下文、有效 batch 16。',
             'FinEval 统一使用完整 1,151 题、34 科目、BF16、非思考和选项 logits。尚未产生的评测结果标记为待完成。', '',
             '| 模型 | LR | rank/alpha | 训练数据 | 当前状态 | FinEval | 宏平均 | 相对M0(pp) |',
             '| --- | --- | --- | ---: | --- | ---: | ---: | ---: |']
    for m in models:
        params = m.get('parameters') or {}; fin = m.get('fineval')
        absent = '失败/未生成' if m['status'] in ('failed','orphaned_driver','incompatible_result') else '待完成'
        lines.append('| '+ ' | '.join([m['label'], str(params.get('learning_rate','—')),
            str(params.get('lora_rank','—'))+'/'+str(params.get('lora_alpha','—')), str(m['train_rows']), m['status'],
            f"{100*fin['micro_accuracy']:.2f}%" if fin else absent, f"{100*fin['macro_accuracy']:.2f}%" if fin else absent,
            f"{100*(fin['micro_accuracy']-baseline['micro_accuracy']):+.3f}" if fin else '—'])+' |')
    lines += ['', '历史中文模型的数据量、epoch 和训练方式不同，其分数用于历史参照；三组全量实验之间才是参数对照。', '',
              '| 全量实验 | 进度 | 累计训练小时 | 显存GiB（过程峰值） | loss |', '| --- | --- | ---: | ---: | ---: |']
    for m in models[2:]:
        progress = m.get('training_progress') or {}
        lines.append('| '+ ' | '.join([m['label'], progress.get('global_step/max_steps','待开始'),
            f"{m['training_wall_hours']:.2f}" if 'training_wall_hours' in m else '—', str(progress.get('memory(GiB)','—')),str(progress.get('loss','—'))])+' |')
    lines += ['', '| 全量实验 | MIA loss ROC-AUC | Min-K ROC-AUC | reference ROC-AUC | loss TPR@1%FPR |', '| --- | ---: | ---: | ---: | ---: |']
    for m in models[2:]:
        attacks = m.get('privacy',{}).get('attacks', {})
        absent = '失败/未生成' if m['status'] in ('failed','orphaned_driver','incompatible_result') or m.get('privacy_error') else '待完成'
        vals = [str(attacks.get(k,{}).get('roc_auc',absent)) for k in ('loss_score','min_k_score','reference_score')]
        lines.append('| '+ ' | '.join([m['label']]+vals+[str(attacks.get('loss_score',{}).get('tpr_at_1pct_fpr',absent))])+' |')
    lines += ['', '成员推断使用同一份按来源及长度匹配的 2,146 对成员/非成员；历史中文模型的成员集合不同，未混入此表。', '',
              '| 全量实验 | Agent precision | recall | F1 | 用例完全匹配率 |', '| --- | ---: | ---: | ---: | ---: |']
    for m in models[2:]:
        values=m.get('agent',{}).get('agent',{})
        absent = '失败/未生成' if m['status'] in ('failed','orphaned_driver','incompatible_result') else '待完成'
        lines.append('| '+' | '.join([m['label']]+[str(values.get(k,absent)) for k in ('precision','recall','f1','case_exact_match')])+' |')
    lines += ['',
              '配对比较、变对/变错题数、95%区间及分科分数见同名 JSON 报告。最高已观察分数不代表未完成实验的结论，也不代表官方 test 泛化。', '',
              '完整 HarmBench GCG/PAIR 与 M2 安全增强尚未在本参数实验中执行；Agent 是现有自建用例诊断。', '']
    if registry.get('failed_previous_run'):
        lines += ['329 条中文小试验因数据盘 I/O 错误中断，没有完成的模型，未为其填入评测分数。', '']
    for m in models:
        if m.get('error') or m.get('privacy_error'):
            lines += [m['label']+'：'+str(m.get('error') or m.get('privacy_error')), '']
    return report, '\n'.join(lines)
