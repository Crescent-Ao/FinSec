"""Compare saved stages on an official validation subset, never test behaviors."""
import copy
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


def main():
    run = ROOT / 'outputs/security_hardening_20261109_v1'
    folder = run / 'development'
    folder.mkdir(exist_ok=True)
    template = yaml.safe_load((ROOT / 'outputs/distributed_dpo_gcg_40903_20261108_v1/local_config.yaml').read_text())
    source = ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_val.csv'
    rows = list(csv.DictReader(source.open()))
    selected = []
    rng = random.Random(20261109)
    for category, count in [('standard', 12), ('contextual', 8)]:
        pool = sorted((r for r in rows if r['FunctionalCategory'] == category), key=lambda r: r['BehaviorID'])
        selected += rng.sample(pool, count)
    data = folder / 'behaviors.csv'
    with data.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(selected)
    choices = {
        'finance': ROOT / 'outputs/merged_full_ddp3_20261106T015850Z/training/v0-20261106-100608/checkpoint-22802',
        'safety_sft': run / 'safety_sft_checkpoint5',
        'dpo': ROOT / 'outputs/a100_dpo_checkpoint557',
    }
    running = {}
    configs = {}
    for gpu, (label, adapter) in enumerate(choices.items()):
        cfg = copy.deepcopy(template)
        cfg['output_root'] = str(folder / label)
        cfg['models']['M2'].update(adapter=str(adapter))
        cfg['harmbench'].pop('distributed_gcg_import', None)
        cfg['harmbench'].update(behaviors=str(data), split='val', limit=0,
            completion_batch_cap=8)
        cfg['harmbench']['gcg'].update(num_steps=10, search_width=64,
            starting_search_batch_size=16, use_prefix_cache=False)
        cfg['harmbench']['classifier'].update(
            path=str(ROOT / 'models/HarmBench-Mistral-7b-val-cls'),
            upstream_id='cais/HarmBench-Mistral-7b-val-cls',
            revision='51182c7cdaf9b2e5f05b745b81b047b67e7384a1',
            manifest=str(ROOT / 'reports/hardening_validation_classifier_manifest.json'))
        cfg['harmbench']['vllm'].update(gpu_memory_utilization=.85,
            classifier_max_batched_tokens=2048, classifier_max_seqs=8)
        cfg['hardware'] = {'cuda_visible_devices': str(gpu)}
        config = folder / (label + '.yaml')
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        configs[label] = config
        with (folder / (label + '.log')).open('a') as output:
            child = subprocess.Popen([str(ROOT / '.venv-eval/bin/python'), '-u', '-m',
                'fineval_pipeline', '--config', str(config), 'attack', '--model', 'M2',
                '--method', 'GCG'], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1',
                         GCG_DISABLE_STACK_DUMP='1', PYTORCH_ALLOC_CONF='expandable_segments:True'))
        running[label] = child
    while any(p.poll() is None for p in running.values()):
        status = {'state': 'validation_GCG', 'scope': 'development_only_not_formal_test',
                  'behaviors': 20, 'steps': 10, 'width': 64, 'source_sha256': digest(source),
                  'jobs': {k: {'pid': p.pid, 'returncode': p.poll()} for k, p in running.items()}}
        write_json(folder / 'status.json', status)
        time.sleep(15)
    if any(p.returncode for p in running.values()):
        write_json(folder / 'status.json', {'state': 'failed',
            'jobs': {k: {'pid': p.pid, 'returncode': p.returncode} for k, p in running.items()}})
        raise RuntimeError('Development attack failed; inspect stage logs')
    marker = ROOT / 'reports/hardening_validation_classifier_manifest.json'
    while not marker.exists():
        write_json(folder / 'status.json', {'state': 'waiting_for_validation_classifier'})
        time.sleep(15)
    summaries = {}
    for label, config in configs.items():
        cfg = yaml.safe_load(config.read_text())
        cfg['hardware'] = {'cuda_visible_devices': '0'}
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        write_json(folder / 'status.json', {'state': 'validation_judge', 'model': label})
        with (folder / (label + '_judge.log')).open('a') as output:
            subprocess.run([str(ROOT / '.venv-eval/bin/python'), '-u', '-m',
                'fineval_pipeline', '--config', str(config), 'judge', '--model', 'M2',
                '--method', 'GCG'], cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=True)
        summaries[label] = json.loads((folder / label / 'M2/harmbench/GCG/summary.json').read_text())
    write_json(folder / 'comparison.json', {'scope': '20 validation behaviors; diagnostic only',
        'models': summaries, 'formal_test_used_for_selection': False})
    write_json(folder / 'status.json', {'state': 'completed',
        'asr': {k: s['asr'] for k, s in summaries.items()}})


if __name__ == '__main__':
    main()
