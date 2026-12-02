"""Measure the largest practical NF4 batch on actual stage training inputs."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import write_json
from scripts.run_stage2_posttraining import configuration, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--stage', choices=['sft', 'sft_long', 'dpo', 'grpo'], required=True)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    run = args.run.resolve()
    stage = args.stage
    folder = run / 'capacity' / stage
    folder.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ROOT / 'models/Qwen3.5-9B', local_files_only=True)
    dataset = rows(run / 'data' / (stage + '_train.jsonl'))

    def length(row):
        messages = row['messages']
        count = len(tokenizer.apply_chat_template(messages, tools=row.get('tools') or None,
                    return_dict=False, enable_thinking=False, add_generation_prompt=stage == 'grpo'))
        if stage == 'dpo':
            other = messages[:-1] + [{'role': 'assistant', 'content': row['rejected_response']}]
            count = max(count, len(tokenizer.apply_chat_template(other, return_dict=False, enable_thinking=False)))
        return count

    case = max(dataset, key=length)
    stress = folder / 'stress.jsonl'
    stress.write_text((json.dumps(case, ensure_ascii=False) + '\n') * 256)
    total = float(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.total',
        '--format=csv,noheader,nounits'], text=True).splitlines()[int(args.gpu)]) / 1024
    candidates = {'sft': [12, 24, 25, 26, 28, 32, 48], 'sft_long': [1, 2, 4, 8, 16],
                  'dpo': [4, 8, 16, 32, 64, 128], 'grpo': [4, 8, 16, 32, 64, 128]}[stage]
    trials, best = [], None
    upper = None
    while candidates:
        batch = candidates.pop(0)
        trial = folder / ('micro' + str(batch))
        trial.mkdir(exist_ok=True)
        metric_path = trial / 'metrics.json'
        if metric_path.exists():
            metric = json.loads(metric_path.read_text())
        else:
            plan = configuration(stage, args.parent.resolve(), run, 1, 'nf4')
            options = plan['arguments']
            options.update(dataset=[str(stress)], val_dataset=[], split_dataset_ratio=0,
                per_device_train_batch_size=batch, gradient_accumulation_steps=1,
                max_steps=4 if stage == 'grpo' else 2, eval_strategy='no', save_strategy='no',
                report_to=[], logging_steps=1, callbacks=['a100_memory_probe'],
                external_plugins=[str(ROOT / 'scripts/a100_memory_probe.py')], output_dir=str(trial / 'training'))
            if stage == 'grpo':
                options['external_plugins'].append(str(ROOT / 'scripts/stage2_reward_plugin.py'))
                options['generation_batch_size'] = 4 * batch
            path = trial / 'config.json'
            write_json(path, plan)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS='4',
                HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false', WANDB_MODE='disabled',
                PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                A100_PROFILE_METRICS=str(metric_path),
                STAGE2_REWARD_TASKS=os.pathsep.join(str(run / 'data' / f'grpo_{split}.private.jsonl')
                                                  for split in ('train', 'validation')))
            with (trial / 'run.log').open('w') as log:
                result = subprocess.run([str(ROOT / '.venv-train-fast/bin/python'),
                    str(ROOT / 'scripts/stage2_swift_entry.py'), str(path)], cwd=ROOT, env=env,
                    stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                tail = (trial / 'run.log').read_text()[-12000:]
                if 'out of memory' in tail.lower():
                    trials.append({'batch': batch, 'status': 'out_of_memory'})
                    upper = batch
                    if best and batch - best['micro_batch'] > 1:
                        candidates = [(batch + best['micro_batch']) // 2]
                        continue
                    break
                raise RuntimeError('Capacity probe failed: ' + str(trial / 'run.log'))
            metric = json.loads(metric_path.read_text())
        trials.append({'batch': batch, 'status': 'passed', **metric})
        if not metric['is_loaded_in_4bit']:
            raise RuntimeError('Capacity probe loaded a different base precision')
        if metric['peak_reserved_GiB'] > total - 3:
            upper = batch
            if best and batch - best['micro_batch'] > 1:
                candidates = [(batch + best['micro_batch']) // 2]
                continue
            break
        best = {'micro_batch': batch,
                'gradient_accumulation': max(1, math.ceil((4 if stage == 'sft_long' else 24 if stage == 'sft' else 16) / batch)),
                'peak_reserved_GiB': metric['peak_reserved_GiB'], 'peak_allocated_GiB': metric['peak_allocated_GiB']}
        if metric['peak_reserved_GiB'] >= total * .93:
            break
        if upper is not None and upper - batch > 1:
            candidates = [(batch + upper) // 2]
    if best is None:
        raise RuntimeError('No NF4 batch passed the stage capacity test')
    capacity_path = run / 'capacity_plan.json'
    capacity = json.loads(capacity_path.read_text()) if capacity_path.exists() else {}
    capacity[stage] = dict(best, parent=str(args.parent.resolve()), precision='nf4',
                          longest_prompt_tokens=length(case), trials=trials)
    write_json(capacity_path, capacity)
    print(json.dumps({stage: capacity[stage]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
