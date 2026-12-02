#!/usr/bin/env bash
# Source this file from any directory. CUDA_VISIBLE_DEVICES can be overridden.
QWEN_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$QWEN_PROJECT_ROOT/.venv/bin/activate"
export HF_HOME="$QWEN_PROJECT_ROOT/.cache/huggingface"
export MODELSCOPE_CACHE="$QWEN_PROJECT_ROOT/.cache/modelscope"
export MPLCONFIGDIR="$QWEN_PROJECT_ROOT/.cache/matplotlib"
if [[ -f "$QWEN_PROJECT_ROOT/env.local.sh" ]]; then
  source "$QWEN_PROJECT_ROOT/env.local.sh"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TOKENIZERS_PARALLELISM=false
export MODEL_PATH="$QWEN_PROJECT_ROOT/models/Qwen3.5-9B"
