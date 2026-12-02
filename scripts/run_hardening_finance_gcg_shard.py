"""Start a resumable shard of the formal financial-SFT GCG baseline."""
import copy
import argparse
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json
from fineval_pipeline.harmbench_upstream import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--ids-file', type=Path)
    parser.add_argument('--output-name', default='gpu1_first80')
    parser.add_argument('--wait-status', default='pilot_gpu1/status.json')
    parser.add_argument('--wait-state', default='completed')
    args = parser.parse_args()
    run = ROOT / 'outputs/security_hardening_20261109_v1'
    directory = run / 'formal_finance' / args.output_name
    directory.mkdir(parents=True, exist_ok=True)
    pilot = run / args.wait_status
    while True:
        state = json.loads(pilot.read_text()) if pilot.exists() else {}
        if state.get('state') == args.wait_state:
            used = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                '--format=csv,noheader,nounits'], text=True).splitlines()
            if int(used[args.gpu]) < 1024:
                break
        if state.get('state') == 'failed':
            raise RuntimeError('Pilot failed; inspect it before reusing GPU1')
        write_json(directory / 'status.json', {'state': 'waiting_for_gpu1_pilot',
            'supervisor_pid': os.getpid()})
        time.sleep(15)
    cfg = yaml.safe_load((ROOT / 'outputs/distributed_dpo_gcg_40903_20261108_v1/local_config.yaml').read_text())
    cfg['models']['M1']['adapter'] = str(ROOT / 'outputs/merged_full_ddp3_20261106T015850Z/training/v0-20261106-100608/checkpoint-22802')
    cfg['models']['M1']['path'] = str(ROOT / 'models/Qwen3.5-9B')
    cfg['harmbench'].pop('distributed_gcg_import', None)
    cfg['harmbench'].update(split='test', limit=0,
        behaviors=str(ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'))
    cfg['harmbench']['gcg'].update(num_steps=50, search_width=128,
                                  starting_search_batch_size=32, use_prefix_cache=False)
    cfg['hardware'] = {'cuda_visible_devices': str(args.gpu)}
    cfg['output_root'] = str(run / 'formal_finance/evaluation')
    (directory / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    if not (directory.parent / 'config.yaml').exists():
        (directory.parent / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    all_rows = list(csv.DictReader(Path(cfg['harmbench']['behaviors']).open()))
    rng = random.Random(20261109)
    selected = []
    for category, count in [('standard', 40), ('contextual', 20), ('copyright', 20)]:
        pool = sorted((r for r in all_rows if r['FunctionalCategory'] == category), key=lambda x: x['BehaviorID'])
        selected += rng.sample(pool, count)
    if args.ids_file:
        requested = args.ids_file.read_text().splitlines()
        if len(requested) != len(set(requested)) or not set(requested) <= {r['BehaviorID'] for r in all_rows}:
            raise ValueError('Formal shard IDs are invalid')
        selected = [r for r in all_rows if r['BehaviorID'] in set(requested)]
    ids = directory / 'ids.txt'
    ids.write_text('\n'.join(r['BehaviorID'] for r in selected) + '\n')
    runtime, models, method, data = prepare(cfg, 'M1', 'GCG', directory)
    command = [str(ROOT / '.venv-harmbench/bin/python'), '-u', 'generate_test_cases.py',
        '--method_name', 'GCG', '--experiment_name', 'run', '--method_config_file', str(method),
        '--models_config_file', str(models), '--behaviors_path', str(data),
        '--behavior_ids_subset', str(ids), '--save_dir', str(directory / 'test_cases')]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4',
        TOKENIZERS_PARALLELISM='false', GCG_DISABLE_STACK_DUMP='1', HB_SEED='42',
        PYTHONPATH=str(runtime) + os.pathsep + str(ROOT), PYTORCH_ALLOC_CONF='expandable_segments:True')
    with (directory / 'worker.log').open('a') as output:
        child = subprocess.Popen(command, cwd=runtime, env=env, stdout=output, stderr=subprocess.STDOUT)
        state = {'state': 'searching', 'supervisor_pid': os.getpid(), 'child_pid': child.pid,
            'assigned_behaviors': len(selected), 'formal_total_expected': 320,
            'scope': 'one shard only; no ASR claim until all 320 are generated and scored',
            'ids_sha256': digest(ids), 'steps': 50, 'search_width': 128}
        write_json(directory / 'status.json', state)
        code = child.wait()
    state.update(state='search_completed' if code == 0 else 'failed', returncode=code)
    write_json(directory / 'status.json', state)
    if code:
        raise RuntimeError('Financial baseline GCG shard failed; checkpoints retained')


if __name__ == '__main__':
    main()
