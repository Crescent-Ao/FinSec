#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
UV_BIN="${UV_BIN:-uv}"
"$UV_BIN" venv .venv-harmbench --python .python/cpython-3.11.15-linux-x86_64-gnu/bin/python3.11 --allow-existing
if [[ -f requirements.harmbench.lock.txt ]]; then
  "$UV_BIN" pip sync --python .venv-harmbench/bin/python --torch-backend=cu129 requirements.harmbench.lock.txt
else
  "$UV_BIN" pip install --python .venv-harmbench/bin/python --torch-backend=cu129 -r requirements.harmbench.in
fi
"$UV_BIN" pip install --python .venv-harmbench/bin/python https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
"$UV_BIN" pip check --python .venv-harmbench/bin/python
"$UV_BIN" pip freeze --python .venv-harmbench/bin/python > requirements.harmbench.lock.txt
echo 'Independent HarmBench/vLLM environment prepared. Training .venv unchanged.'
