#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$TASK_ROOT/env.sh"
RUN_DIR="${1:?Usage: train_finance_pilot.sh /absolute/frozen/run/directory}"
shift
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-$RUN_DIR/training}"
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled
export OMP_NUM_THREADS=4
python - "$RUN_DIR" "$TRAIN_OUTPUT_DIR" <<'PY'
import hashlib, json, sys
from pathlib import Path
import torch
assert torch.cuda.is_available(), 'GPU access required'
p = Path(sys.argv[1])
m = json.loads((p/'manifest.json').read_text())
for s in ('train','validation'):
    assert hashlib.sha256((p/f'{s}.jsonl').read_bytes()).hexdigest() == m['splits'][s]['training_file_sha256']
assert not list(Path(sys.argv[2]).glob('**/checkpoint-*')), 'Refusing to overwrite an existing run'
PY
swift sft \
  --model "$MODEL_PATH" --model_type qwen3_5 --use_hf true \
  --tuner_type lora --quant_method bnb --quant_bits 4 \
  --bnb_4bit_compute_dtype bfloat16 --bnb_4bit_quant_type nf4 \
  --bnb_4bit_use_double_quant true --torch_dtype bfloat16 \
  --dataset "$RUN_DIR/train.jsonl" --val_dataset "$RUN_DIR/validation.jsonl" \
  --split_dataset_ratio 0 --num_train_epochs 2 --max_length 512 \
  --per_device_train_batch_size "${TRAIN_MICRO_BATCH:-1}" --per_device_eval_batch_size "${TRAIN_EVAL_BATCH:-1}" \
  --gradient_accumulation_steps "${TRAIN_GRAD_ACCUM:-16}" --learning_rate 0.00005 \
  --warmup_ratio 0.05 --lr_scheduler_type cosine --seed 42 --data_seed 42 \
  --lora_rank 8 --lora_alpha 16 --lora_dropout 0.05 --target_modules all-linear \
  --freeze_vit true --freeze_aligner true --gradient_checkpointing "${TRAIN_GRAD_CHECKPOINT:-true}" \
  --attn_impl sdpa --add_non_thinking_prefix true \
  --dataset_num_proc 1 --dataloader_num_workers 0 \
  --eval_strategy epoch --save_strategy epoch --save_total_limit 2 \
  --load_best_model_at_end true --metric_for_best_model loss --greater_is_better false \
  --logging_steps 1 --report_to none --output_dir "$TRAIN_OUTPUT_DIR" "$@"
