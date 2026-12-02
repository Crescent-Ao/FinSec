#!/usr/bin/env python3
"""Run both frozen Pi-MAS benchmark and 17-rule extended benchmark for one NF4 model arm."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', required=True, help='Adapter directory path or "none" for base model')
    ap.add_argument('--out-dir', required=True, help='Output root directory for pi_mas/ and extended/')
    ap.add_argument('--base-model', default=str(ROOT / 'models/Qwen3.5-9B'))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd_pi = [
        'node', 'pi_crypto_agent/evaluate_finsec_pi.mjs',
        '--base', args.base_model,
        '--adapter', args.adapter,
        '--out-dir', str(out_dir / 'pi_mas'),
    ]
    print(f'[eval_model_arm] Running: {" ".join(cmd_pi)}', flush=True)
    subprocess.run(cmd_pi, cwd=str(ROOT), env=os.environ.copy(), check=True)

    cmd_ext = [
        sys.executable, '-u', 'scripts/eval_agent_extended.py',
        '--base-model', args.base_model,
        '--adapter', args.adapter,
        '--out-dir', str(out_dir / 'extended'),
    ]
    print(f'[eval_model_arm] Running: {" ".join(cmd_ext)}', flush=True)
    subprocess.run(cmd_ext, cwd=str(ROOT), env=os.environ.copy(), check=True)


if __name__ == '__main__':
    main()
