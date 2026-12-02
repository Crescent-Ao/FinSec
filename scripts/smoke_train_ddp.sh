#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_VISIBLE_DEVICES=1,2
source "$TASK_ROOT/env.sh"
export NPROC_PER_NODE=2
export NNODES=1
export NODE_RANK=0
export MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-$(python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')}"
# RTX 4090: use NCCL shared-memory/socket transports on this single host.
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS=4
export SMOKE_MAX_STEPS=2
export SMOKE_OUTPUT_DIR="$TASK_ROOT/outputs/environment_smoke_ddp"
bash "$TASK_ROOT/scripts/smoke_train.sh" \
  --external_plugins "$TASK_ROOT/scripts/ddp_probe.py" \
  --callbacks ddp_probe \
  --ddp_find_unused_parameters false
