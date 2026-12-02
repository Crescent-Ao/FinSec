#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
source "$TASK_ROOT/env.sh"
export DISTILLED_RUN="${1:?Usage: train_distilled_finance.sh RUN [probe]}"
exec 9>"$DISTILLED_RUN/trainer.lock"
flock -n 9
export DISTILLED_PROBE=0
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python - "$DISTILLED_RUN" "$TASK_ROOT" <<'PY'
import hashlib,json,sys
from pathlib import Path
run,root=map(Path,sys.argv[1:]);m=json.loads((run/'manifest.json').read_text())
assert not (run/'INVALIDATED.json').exists(), 'Invalidated run'
baseline_path=Path(__import__('os').environ.get('TRAIN_BASELINE_ROOT','outputs/finance_experiments/distilled_v1_baseline'))
summary=json.loads((baseline_path/'M0/fineval/summary.json').read_text())
assert summary['examples']==1151 and summary['subjects']==34
assert summary['model_identity']['precision']=='bf16'
ids=set();groups=set();source_groups=set()
for split,item in m['splits'].items():
    assert len(item['ids'])==len(set(item['ids']))==item['rows']
    assert not ids.intersection(item['ids']);ids.update(item['ids'])
    assert not groups.intersection(item['groups']);groups.update(item['groups'])
    assert item['source_groups'] and not source_groups.intersection(item['source_groups'])
    source_groups.update(item['source_groups'])
    p=Path(item['records_path']);assert hashlib.sha256(p.read_bytes()).hexdigest()==item['source_sha256']
    if split!='privacy_nonmembers':
        p=run/(split+'.jsonl');assert hashlib.sha256(p.read_bytes()).hexdigest()==item['training_file_sha256']
(run/'baseline_before_training.json').write_text(json.dumps(summary,indent=2))
PY
python "$TASK_ROOT/scripts/training_options.py" "$DISTILLED_RUN" > "$DISTILLED_RUN/resolved_training_flags.txt"
mapfile -t TRAIN_HYPER_ARGS < "$DISTILLED_RUN/resolved_training_flags.txt"
TRAIN_INPUT="$DISTILLED_RUN/train.jsonl"
TRAIN_DEST="$DISTILLED_RUN/training"
EXTRA_ARGS=(--num_train_epochs 1 --gradient_accumulation_steps 16 --eval_strategy epoch --save_strategy epoch --load_best_model_at_end true --metric_for_best_model loss --greater_is_better false)
DATASET_PROCESSES=1
if python -c 'import json,os,sys; sys.exit(json.load(open(os.environ["DISTILLED_RUN"]+"/manifest.json")).get("data_scale")!="full_filtered")'; then
  EXTRA_ARGS=(--num_train_epochs 1 --gradient_accumulation_steps 16 --eval_strategy steps --eval_steps 1000 --save_strategy steps --save_steps 250 --load_best_model_at_end false --metric_for_best_model loss --greater_is_better false)
  DATASET_PROCESSES=8
fi
if [[ "${2:-}" == probe ]]; then
  export DISTILLED_PROBE=1
  TRAIN_INPUT="$DISTILLED_RUN/longest_probe.jsonl"
  TRAIN_DEST="$DISTILLED_RUN/memory_probe"
  python - "$DISTILLED_RUN" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
def records():
 for split in ('train','validation'):
  with (p/(split+'.records.jsonl')).open() as f:
   for s in f:yield json.loads(s)
r=max(records(),key=lambda r:r['tokens']);(p/'longest_probe.jsonl').write_text(json.dumps({'messages':r['messages']},ensure_ascii=False)+'\n')
print('Longest-sequence memory probe:',r['id'],r['tokens'])
PY
  EXTRA_ARGS=(--max_steps 1 --gradient_accumulation_steps 1 --eval_strategy no --save_strategy no --load_best_model_at_end false)
fi
export DISTILLED_AUDIT="$TRAIN_DEST/audit.json"
mkdir -p "$TRAIN_DEST"
if [[ "$DISTILLED_PROBE" == 0 ]]; then
  test -f "$DISTILLED_RUN/memory_probe/audit.json"
  if [[ -z "${TRAIN_RESUME_CHECKPOINT:-}" ]]; then
    test -z "$(find "$TRAIN_DEST" -name 'checkpoint-*' -print -quit)"
  else
    EXTRA_ARGS+=(--resume_from_checkpoint "$TRAIN_RESUME_CHECKPOINT" --load_args false)
  fi
fi
swift sft \
  --model "$MODEL_PATH" --model_type qwen3_5 --use_hf true \
  --tuner_type lora --quant_method bnb --quant_bits 4 \
  --bnb_4bit_compute_dtype bfloat16 --bnb_4bit_quant_type nf4 \
  --bnb_4bit_use_double_quant true --torch_dtype bfloat16 \
  --dataset "$TRAIN_INPUT" --val_dataset "$DISTILLED_RUN/validation.jsonl" \
  --split_dataset_ratio 0 --max_length 4096 --truncation_strategy delete \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --lr_scheduler_type cosine --seed 42 --data_seed 42 \
  --target_modules all-linear "${TRAIN_HYPER_ARGS[@]}" \
  --freeze_vit true --freeze_aligner true --gradient_checkpointing true \
  --attn_impl sdpa --add_non_thinking_prefix true --use_logits_to_keep true \
  --dataset_num_proc "$DATASET_PROCESSES" --dataloader_num_workers 0 \
  --external_plugins "$TASK_ROOT/scripts/distilled_training_audit.py" --callbacks distilled_audit \
  --save_total_limit 2 --logging_steps 1 --report_to none --output_dir "$TRAIN_DEST" "${EXTRA_ARGS[@]}"
