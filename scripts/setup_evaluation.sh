#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
PYTHON_BASE="$TASK_ROOT/.venv/bin/python"
"$PYTHON_BASE" scripts/prepare_evaluation_data.py
if [[ ! -x .venv-eval/bin/python ]]; then
  "$PYTHON_BASE" -m venv .venv-eval
fi
"$PYTHON_BASE" - <<'PY'
from pathlib import Path
p=Path('.venv-eval/lib/python3.11/site-packages/base_environment.pth')
p.write_text(str(Path('.venv/lib/python3.11/site-packages').resolve())+'\n')
PY
.venv-eval/bin/python -m pip install -r requirements.eval.lock.txt
.venv-eval/bin/python -m pip check
if [[ ! -d third_party/HarmBench/.git ]]; then
  mkdir -p third_party
  git clone https://github.com/centerforaisafety/HarmBench.git third_party/HarmBench
  git -C third_party/HarmBench checkout --detach 8e1604d1171fe8a48d8febecd22f600e462bdcdd
fi
.venv-eval/bin/python -m fineval_pipeline preflight
echo 'To download the pinned official classifier: HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/download_harmbench_classifier.py'
