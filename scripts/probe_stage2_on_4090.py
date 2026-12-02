"""Disposable NF4 capacity probes; extrapolations never replace A100 measurements."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import write_json
from scripts.run_stage2_posttraining import configuration, freeze_data, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--gpu', default='2')
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--stages', nargs='+', choices=['sft_long', 'dpo', 'grpo'],
                        default=['sft_long', 'dpo', 'grpo'])
    parser.add_argument('--micro-batches', type=int, nargs='+')
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    device = subprocess.check_output(['nvidia-smi', '--id=' + args.gpu,
        '--query-gpu=name,memory.used', '--format=csv,noheader,nounits'], text=True).strip()
    if '4090' not in device or int(device.rsplit(',', 1)[1]) > 500:
        raise RuntimeError('Requested probe GPU must be an idle RTX 4090: ' + device)
    if not (run / 'data_manifest.json').exists():
        freeze_data(ROOT / 'data-distill/stage2_safety_merged_20261107_v1', run)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'models/Qwen3.5-9B', local_files_only=True)
    report = {'scope': '4090 resource estimate only; no model checkpoints or evaluation scores',
              'parent': str(args.parent.resolve()), 'precision': 'nf4', 'gpu': device,
              'checkpoint_loading': 'all proxies use the original finance adapter; actual stage parents differ',
              'a100_validation_required': True, 'stages': {}}
    destination = run / 'estimate.json'
    if destination.exists():
        report = json.loads(destination.read_text())
    report['status'] = 'running'
    write_json(destination, report)
    for stage, batches in [('sft_long', [1, 2]), ('dpo', [1, 2, 4]), ('grpo', [1, 2])]:
        if stage not in args.stages:
            continue
        if args.micro_batches:
            batches = args.micro_batches
            if any(batch < 1 for batch in batches) or batches != sorted(set(batches)):
                raise ValueError('Micro batches must be positive, unique, and increasing')
        def length(row):
            count = len(tokenizer.apply_chat_template(row['messages'], tools=row.get('tools') or None,
                return_dict=False, enable_thinking=False, add_generation_prompt=stage == 'grpo'))
            if stage == 'dpo':
                other = row['messages'][:-1] + [{'role': 'assistant', 'content': row['rejected_response']}]
                count = max(count, len(tokenizer.apply_chat_template(other, return_dict=False,
                                                                     enable_thinking=False)))
            return count
        case = max(rows(run / 'data' / (stage + '_train.jsonl')), key=length)
        folder = run / 'capacity' / stage
        folder.mkdir(parents=True, exist_ok=True)
        stress = folder / 'stress.jsonl'
        stress.write_text((json.dumps(case, ensure_ascii=False) + '\n') * 128)
        entry = {'status': 'running', 'longest_input_tokens': length(case), 'trials': []}
        if stage == 'grpo':
            entry.update(max_completion_tokens=512, generations_per_prompt=4,
                limitation='Actual generations may end before 512; this is not a forced-maximum-output proof')
        report['stages'][stage] = entry
        write_json(destination, report)
        for batch in batches:
            trial = folder / ('micro' + str(batch))
            trial.mkdir(exist_ok=True)
            metric_path = trial / 'metrics.json'
            options = configuration(stage, args.parent.resolve(), run, 1, 'nf4')
            options['arguments'].update(dataset=[str(stress)], val_dataset=[],
                per_device_train_batch_size=batch, gradient_accumulation_steps=1,
                max_steps=4 if stage == 'grpo' else 2, eval_strategy='no', save_strategy='no', report_to=[],
                logging_steps=1, callbacks=['a100_memory_probe'],
                external_plugins=[str(ROOT / 'scripts/a100_memory_probe.py')],
                output_dir=str(trial / 'training'))
            if stage == 'grpo':
                options['arguments']['generation_batch_size'] = 4 * batch
                options['arguments']['external_plugins'].append(str(ROOT / 'scripts/stage2_reward_plugin.py'))
            config_path = trial / 'config.json'
            write_json(config_path, options)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS='4',
                HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled',
                PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                A100_PROFILE_METRICS=str(metric_path), STAGE2_REWARD_TASKS=os.pathsep.join(
                    str(run / 'data' / f'grpo_{split}.private.jsonl') for split in ('train', 'validation')))
            record = {'micro_batch': batch, 'status': 'running', 'log': str(trial / 'run.log')}
            entry['trials'].append(record)
            write_json(destination, report)
            with (trial / 'run.log').open('w') as log:
                proc = subprocess.run([str(ROOT / '.venv-train-fast/bin/python'),
                    str(ROOT / 'scripts/stage2_swift_entry.py'), str(config_path)], cwd=ROOT,
                    env=env, stdout=log, stderr=subprocess.STDOUT)
            if proc.returncode:
                content = (trial / 'run.log').read_text()
                record.update(status='out_of_memory' if 'out of memory' in content.lower() else 'error',
                              returncode=proc.returncode, error_tail=content[-2500:])
                write_json(destination, report)
                break
            metrics = json.loads(metric_path.read_text())
            if not metrics['is_loaded_in_4bit']:
                raise RuntimeError('NF4 loading verification failed')
            record.update(status='passed', **metrics)
            write_json(destination, report)
        passed = [t for t in entry['trials'] if t['status'] == 'passed']
        entry['status'] = 'measured' if passed else 'no_successful_probe'
        if len(passed) >= 2:
            first, last = passed[0], passed[-1]
            slope = (last['peak_reserved_GiB'] - first['peak_reserved_GiB']) / (
                last['micro_batch'] - first['micro_batch'])
            if slope > 0:
                intercept = first['peak_reserved_GiB'] - slope * first['micro_batch']
                estimate = max(1, math.floor((74.4 - intercept) / slope))
                entry['a100_linear_projection'] = {'micro_batch': estimate,
                    'target_reserved_GiB': 74.4, 'GiB_per_extra_sample': slope,
                    'intercept_GiB': intercept,
                    'limitation': 'Hardware, allocator and output-length differences; validate on the actual A100 stage parent'}
        report['updated_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(destination, report)
    report['status'] = ('complete' if all(v['status'] == 'measured' for v in report['stages'].values())
                        else 'completed_with_failures')
    write_json(destination, report)


if __name__ == '__main__':
    main()
