"""Isolated short BF16 LoRA/full fine-tuning probes; never overwrite trained models."""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', help='Comma-separated probe names to run')
    args = parser.parse_args()
    run = ROOT / 'outputs' / ('a100_capacity_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    run.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(ROOT/'models/Qwen3.5-9B', local_files_only=True)
    # Deliberately long supervised text is a stress workload, never financial training data.
    row = {'messages': [{'role': 'user', 'content': '仅用于显存与吞吐测试，请复述测试材料。'},
                        {'role': 'assistant', 'content': '这是一段专用于性能测试的合成文本，不用于训练金融知识。'*600}]}
    (run/'stress.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for _ in range(64)))
    data = ROOT/'data/pilot_luna_v1/train.candidates.jsonl'
    lengths = [len(tokenizer.apply_chat_template(json.loads(x)['messages'], enable_thinking=False, return_dict=False))
               for x in data.read_text().splitlines()]
    report = {'run': str(run), 'gpu': 'A100 80GB', 'pilot_token_range': [min(lengths), max(lengths)],
              'stress_note': '2048-token truncated synthetic supervised text; no FinEval and no quality claim', 'probes': []}
    specs = [('lora_short_b32', 'lora', 32, 512, 'adamw_torch'),
             ('lora_short_b64', 'lora', 64, 512, 'adamw_torch'),
             ('lora_long_b1', 'lora', 1, 2048, 'adamw_torch'),
             ('lora_long_b4', 'lora', 4, 2048, 'adamw_torch'),
             ('full_short_fused', 'full', 1, 512, 'adamw_torch_fused'),
             ('full_long_8bit_optim', 'full', 1, 2048, 'adamw_bnb_8bit'),
             ('full_long_8bit_b2', 'full', 2, 2048, 'adamw_bnb_8bit'),
             ('full_long_8bit_b4', 'full', 4, 2048, 'adamw_bnb_8bit')]
    for name, tuner, batch, length, optim in specs:
        if args.only and name not in args.only.split(','):
            continue
        directory = run/name
        directory.mkdir()
        command = [str(ROOT/'.venv/bin/swift'), 'sft', '--model', str(ROOT/'models/Qwen3.5-9B'),
                   '--model_type', 'qwen3_5', '--use_hf', 'true', '--tuner_type', tuner,
                   '--torch_dtype', 'bfloat16', '--dataset', str(data if length==512 else run/'stress.jsonl'),
                   '--split_dataset_ratio', '0', '--max_steps', '3', '--max_length', str(length),
                   '--truncation_strategy', 'right',
                   '--per_device_train_batch_size', str(batch), '--gradient_accumulation_steps', '1',
                   '--learning_rate', '0.00001', '--warmup_ratio', '0', '--lr_scheduler_type', 'constant',
                   '--seed', '42', '--freeze_vit', 'true', '--freeze_aligner', 'true',
                   '--gradient_checkpointing', 'true', '--attn_impl', 'sdpa', '--add_non_thinking_prefix', 'true',
                   '--dataset_num_proc', '1', '--dataloader_num_workers', '0', '--eval_strategy', 'no',
                   '--save_strategy', 'no', '--load_best_model_at_end', 'false', '--logging_steps', '1',
                   '--report_to', 'none', '--optim', optim, '--output_dir', str(directory/'training'),
                   '--external_plugins', str(ROOT/'scripts/a100_memory_probe.py'), '--callbacks', 'a100_memory_probe']
        if tuner=='lora':
            command += ['--lora_rank', '32', '--lora_alpha', '64', '--target_modules', 'all-linear']
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1', WANDB_MODE='disabled',
                   OMP_NUM_THREADS='4', A100_PROFILE_METRICS=str(directory/'memory.json'))
        (directory/'command.json').write_text(json.dumps(command, indent=2))
        print('START '+name, flush=True)
        started = time.monotonic()
        with (directory/'run.log').open('w') as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        log = (directory/'run.log').read_text(errors='replace')
        entry = {'name': name, 'tuner': tuner, 'micro_batch': batch, 'max_length': length, 'optimizer': optim,
                 'returncode': result.returncode, 'wall_seconds': round(time.monotonic()-started, 2),
                 'status': 'passed' if result.returncode==0 else ('oom' if 'out of memory' in log.lower() else 'failed')}
        if (directory/'memory.json').exists():
            entry.update(json.loads((directory/'memory.json').read_text()))
        for path in (directory/'training').glob('*/logging.jsonl'):
            records = [json.loads(x) for x in path.read_text().splitlines()]
            entry['training_metrics'] = next((r for r in records if 'train_samples_per_second' in r), {})
        if entry['status']=='failed':
            entry['error_tail'] = log[-2500:]
        report['probes'].append(entry)
        (run/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        (ROOT/'reports/a100_capacity_latest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps(entry, ensure_ascii=False), flush=True)
    print('COMPLETE '+str(run), flush=True)


if __name__ == '__main__':
    main()
