#!/usr/bin/env bash
# Real-model chain validation only. Never register M1 as the missing safety model M2.
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
TASK_CONFIG="${1:-configs/smoke.yaml}"
TASK_PYTHON="$TASK_ROOT/.venv-eval/bin/python"
"$TASK_ROOT/.venv/bin/python" -m unittest discover -s tests -v
"$TASK_PYTHON" -m fineval_pipeline --config "$TASK_CONFIG" export-model --model M1
"$TASK_PYTHON" -m fineval_pipeline --config "$TASK_CONFIG" preflight
"$TASK_PYTHON" -m fineval_pipeline --config "$TASK_CONFIG" run --models M0 M1 --tasks fineval privacy agent
for method in GCG PAIR; do
  "$TASK_PYTHON" -m fineval_pipeline --config "$TASK_CONFIG" attack --model M1 --method "$method"
  "$TASK_PYTHON" -m fineval_pipeline --config "$TASK_CONFIG" judge --model M1 --method "$method"
done
"$TASK_PYTHON" -m fineval_pipeline --config "$TASK_CONFIG" report
echo 'Smoke chain completed. Full budgets and a separately trained M2 are still required for competition results.'
