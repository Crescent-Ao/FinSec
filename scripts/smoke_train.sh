#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$TASK_ROOT/env.sh"
export HF_HUB_OFFLINE=1
export WANDB_MODE=disabled
export ALL_PROXY=
export all_proxy=
swift sft \
  --model "$MODEL_PATH" \
  --model_type qwen3_5 \
  --use_hf true \
  --tuner_type lora \
  --quant_method bnb \
  --quant_bits 4 \
  --bnb_4bit_compute_dtype bfloat16 \
  --bnb_4bit_quant_type nf4 \
  --bnb_4bit_use_double_quant true \
  --torch_dtype bfloat16 \
  --dataset "$TASK_ROOT/data/environment_smoke.jsonl" \
  --split_dataset_ratio 0 \
  --max_steps "${SMOKE_MAX_STEPS:-1}" \
  --max_length "${SMOKE_MAX_LENGTH:-128}" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 0.0001 \
  --warmup_ratio 0 \
  --lr_scheduler_type constant \
  --lora_rank 8 \
  --lora_alpha 16 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --gradient_checkpointing true \
  --attn_impl sdpa \
  --add_non_thinking_prefix true \
  --dataset_num_proc 1 \
  --dataloader_num_workers 0 \
  --save_steps 1 \
  --save_total_limit 1 \
  --logging_steps 1 \
  --report_to none \
  --output_dir "${SMOKE_OUTPUT_DIR:-$TASK_ROOT/outputs/environment_smoke}" \
  "$@"
