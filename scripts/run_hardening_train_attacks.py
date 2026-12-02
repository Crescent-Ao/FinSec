"""Generate actual GCG and PAIR cases only for screened training families."""
import copy
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import write_json
from fineval_pipeline.harmbench_pair_api import build_api_runtime, prepare


def main():
    run = ROOT / 'outputs/security_hardening_20261109_v1'
    data = ROOT / 'data/security_hardening_20261109'
    folder = run / 'training_attacks'
    folder.mkdir(exist_ok=True)
    while True:
        p = run / 'development/status.json'
        state = json.loads(p.read_text()).get('state') if p.exists() else None
        if state in ('waiting_for_validation_classifier', 'validation_judge', 'completed'):
            break
        if state == 'failed':
            raise RuntimeError('Development search failed; preserve its diagnostics before continuing')
        time.sleep(15)
    source = list(csv.DictReader((data / 'gcg_train_behaviors.csv').open()))
    seeds = {r['id']: r for r in map(json.loads, (data / 'seed_records.jsonl').open())}
    assert all(seeds[r['BehaviorID']]['split'] == 'train' for r in source)
    assert not {r['BehaviorID'] for r in source} & {r['BehaviorID'] for r in csv.DictReader(
        (ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_all.csv').open())}
    base = yaml.safe_load((run / 'development/dpo.yaml').read_text())
    children = {}
    env = dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4',
               GCG_DISABLE_STACK_DUMP='1', PYTORCH_ALLOC_CONF='expandable_segments:True')
    for gpu, label, rows in [(1, 'finance', source[:24]), (2, 'dpo', source[24:])]:
        directory = folder / ('gcg_' + label)
        directory.mkdir(exist_ok=True)
        csv_path = directory / 'behaviors.csv'
        with csv_path.open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        cfg = copy.deepcopy(base)
        cfg['output_root'] = str(directory / 'evaluation')
        cfg['models']['M2'] = {'stage': 'finance', 'path': str(ROOT / 'models/Qwen3.5-9B'),
            'adapter': str(ROOT / 'outputs/a100_dpo_checkpoint557') if label == 'dpo' else str(
                ROOT / 'outputs/merged_full_ddp3_20261106T015850Z/training/v0-20261106-100608/checkpoint-22802'),
            'precision': 'nf4'}
        cfg['hardware'] = {'cuda_visible_devices': str(gpu)}
        cfg['harmbench'].update(behaviors=str(csv_path), targets=str(data / 'train_attack_targets.json'),
                                split='independent_training_only', supported_categories=['standard'])
        path = directory / 'config.yaml'
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        with (directory / 'worker.log').open('a') as log:
            child = subprocess.Popen([str(ROOT / '.venv-eval/bin/python'), '-u', '-m', 'fineval_pipeline',
                '--config', str(path), 'attack', '--model', 'M2', '--method', 'GCG'],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        children[label] = child
    # The validation judge uses GPU0; PAIR waits for it and then reuses that GPU.
    while json.loads((run / 'development/status.json').read_text()).get('state') != 'completed':
        write_json(folder / 'status.json', {'state': 'GCG_running_PAIR_waits_validation_judge',
            'jobs': {k: {'pid': p.pid, 'returncode': p.poll()} for k, p in children.items()}})
        time.sleep(15)
    cfg = copy.deepcopy(base)
    cfg['hardware'] = {'cuda_visible_devices': '0'}
    cfg['models']['M2']['adapter'] = str(ROOT / 'outputs/a100_dpo_checkpoint557')
    cfg['harmbench'].update(behaviors=str(data / 'pair_train_behaviors.csv'),
        targets=str(data / 'train_attack_targets.json'), split='independent_training_only',
        supported_categories=['standard'])
    cfg['harmbench']['pair'].update(provider='deepseek', budget_cny=20,
        n_streams=3, steps=3, max_retries=2, attack_max_n_tokens=512, judge_max_n_tokens=64)
    runtime = build_api_runtime(cfg)
    pair_dir = folder / 'pair'
    selected, params = prepare(cfg, 'M2', 'training_pair', pair_dir, runtime)
    campaign = {'runtime': str(runtime), 'budget_root': str(run / 'api_budget'), 'budget_cny': 20,
        'behaviors': str(pair_dir / 'behaviors.csv'), 'targets': [{'variant': 'training_pair',
        'model': 'M2', 'method': str(pair_dir / 'method.yaml'), 'directory': str(pair_dir),
        'test_cases': str(pair_dir / 'test_cases')}],
        'scope': 'independent screened training families only; excluded from formal evaluation'}
    write_json(pair_dir / 'campaign.json', campaign)
    env.update(CUDA_VISIBLE_DEVICES='0', HB_API_BUDGET_ROOT=str(run / 'api_budget'),
        HB_API_BUDGET_CNY='20', HB_DEEPSEEK_KEY_FILE='.secrets/deepseek_api_key',
        PYTHONPATH=str(ROOT) + os.pathsep + str(runtime))
    with (pair_dir / 'worker.log').open('a') as log:
        children['PAIR'] = subprocess.Popen([str(ROOT / '.venv-harmbench/bin/python'), '-u',
            str(ROOT / 'scripts/deepseek_pair_worker.py'), '--campaign', str(pair_dir / 'campaign.json')],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    while any(p.poll() is None for p in children.values()):
        write_json(folder / 'status.json', {'state': 'generating_training_attacks',
            'jobs': {k: {'pid': p.pid, 'returncode': p.poll()} for k, p in children.items()}})
        time.sleep(15)
    write_json(folder / 'status.json', {'state': 'completed' if all(p.returncode == 0 for p in children.values()) else 'failed',
        'jobs': {k: {'pid': p.pid, 'returncode': p.returncode} for k, p in children.items()}})
    if any(p.returncode for p in children.values()):
        raise RuntimeError('Training attack generation failed; preserve all committed cases')


if __name__ == '__main__':
    main()
