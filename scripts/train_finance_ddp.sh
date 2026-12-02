#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES=1,2
export NPROC_PER_NODE=2 NNODES=1 NODE_RANK=0
export MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-29673}"
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export TRAIN_MICRO_BATCH=8 TRAIN_GRAD_ACCUM=1 TRAIN_EVAL_BATCH=4
export TRAIN_GRAD_CHECKPOINT=true
bash "$TASK_ROOT/scripts/train_finance_pilot.sh" "$@" --ddp_find_unused_parameters false
