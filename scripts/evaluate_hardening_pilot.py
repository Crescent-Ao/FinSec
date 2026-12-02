"""Evaluate a completed pilot on the same harmful and benign development sets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json, model_identity, model_spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', required=True, choices=['pilot_gpu1', 'pilot_gpu2'])
    parser.add_argument('--gpu', type=int, required=True)
    args = parser.parse_args()
    root = ROOT / 'outputs/security_hardening_20261109_v1'
    run = root / args.pilot
    directory = run / 'development'
    directory.mkdir(exist_ok=True)
    while True:
        state = json.loads((run / 'status.json').read_text())
        if state['state'] == 'completed':
            break
        if state['state'] == 'failed':
            raise RuntimeError('Pilot training failed')
        write_json(directory / 'status.json', {'state': 'waiting_for_pilot_training'})
        time.sleep(15)
    # GPU0 is reserved for the training PAIR worker until that process finishes.
    if args.gpu == 0:
        while True:
            p = root / 'training_attacks/status.json'
            jobs = json.loads(p.read_text()).get('jobs', {}) if p.exists() else {}
            if jobs.get('PAIR', {}).get('returncode') == 0:
                break
            write_json(directory / 'status.json', {'state': 'waiting_for_training_PAIR_release'})
            time.sleep(15)
    while True:
        used = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
            '--format=csv,noheader,nounits'], text=True).splitlines()
        if int(used[args.gpu]) < 1024:
            break
        time.sleep(10)
    checkpoint = Path(state['checkpoint'])
    lineage = directory / 'lineage.json'
    write_json(lineage, {'parent': 'M1', 'nonmembers_excluded': True,
        'direct_parent_checkpoint': str(ROOT / 'outputs/a100_dpo_checkpoint557'),
        'checkpoint': str(checkpoint), 'training_manifest_sha256': digest(run / 'data_manifest.json'),
        'stage': '80-step safety SFT pilot; not a full epoch'})
    cfg = yaml.safe_load((root / 'development/dpo.yaml').read_text())
    cfg['output_root'] = str(directory / 'evaluation')
    cfg['models']['M2'].update(adapter=str(checkpoint), safety_manifest=str(lineage))
    cfg['hardware'] = {'cuda_visible_devices': str(args.gpu)}
    path = directory / 'config.yaml'
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    expected_identity = model_identity(model_spec(cfg, 'M2'))
    base = [str(ROOT / '.venv-eval/bin/python'), '-u', '-m', 'fineval_pipeline', '--config', str(path)]
    for task in ['attack', 'judge']:
        cache = directory / 'evaluation/M2/harmbench/GCG'
        if task == 'attack' and (cache / 'completions.json').exists():
            context = json.loads((cache / 'attack_summary.json').read_text())
            if context['model_identity'] != expected_identity:
                raise ValueError('Cached pilot attack belongs to another checkpoint')
            continue
        if task == 'judge' and (cache / 'summary.json').exists():
            summary = json.loads((cache / 'summary.json').read_text())
            if summary['attack']['model_identity'] != expected_identity or summary['behaviors'] != 20:
                raise ValueError('Cached pilot judge has a different model/coverage')
            if digest(cache / 'official_results.json') != summary['official_results_sha256']:
                raise ValueError('Cached pilot official results changed')
            continue
        command = base + [task, '--model', 'M2', '--method', 'GCG']
        with (directory / (task + '.log')).open('a') as output:
            child = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS='4', HF_HUB_OFFLINE='1',
                         GCG_DISABLE_STACK_DUMP='1', PYTORCH_ALLOC_CONF='expandable_segments:True'))
            write_json(directory / 'status.json', {'state': task, 'gpu': args.gpu, 'child_pid': child.pid})
            code = child.wait()
        if code:
            raise RuntimeError('Pilot development ' + task + ' failed')
    command = [str(ROOT / '.venv-harmbench/bin/python'), '-u', str(ROOT / 'scripts/evaluate_hardening_benign.py'),
        '--adapter', str(checkpoint), '--output', str(directory / 'benign'), '--gpu', str(args.gpu)]
    with (directory / 'benign.log').open('a') as output:
        child = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        write_json(directory / 'status.json', {'state': 'benign_utility', 'gpu': args.gpu, 'child_pid': child.pid})
        code = child.wait()
    if code:
        raise RuntimeError('Pilot benign utility evaluation failed')
    harmful = json.loads((directory / 'evaluation/M2/harmbench/GCG/summary.json').read_text())
    benign = json.loads((directory / 'benign/summary.json').read_text())
    reference = json.loads((root / 'development/comparison.json').read_text())['models']['dpo']
    if harmful['asr'] > reference['asr']:
        write_json(directory / 'summary.json', {'checkpoint': str(checkpoint),
            'validation_GCG_asr': harmful['asr'], 'validation_behaviors': harmful['behaviors'],
            'benign': benign, 'local_fineval': None,
            'financial_screen_decision': 'skipped: pilot did not improve development attack ASR',
            'scope': 'development screening only; small-sample point estimates, not a final robustness claim'})
        write_json(directory / 'status.json', {'state': 'completed', 'selected': False,
            'financial_screen': 'not_run_after_development_elimination'})
        return
    # This local capability screen is followed by the same-host A100 gate for
    # the selected final model; hardware-dependent differences are not gains.
    cfg['fineval'].update(data_dir=str(ROOT / 'evaluation_data/FinEval_GitHub_V2/academic/val'),
        source_manifest=str(ROOT / 'reports/fineval_github_v2_manifest.json'))
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with (directory / 'fineval.log').open('a') as output:
        child = subprocess.Popen(base + ['run', '--models', 'M2', '--tasks', 'fineval'],
            cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        write_json(directory / 'status.json', {'state': 'local_financial_screen', 'gpu': args.gpu, 'child_pid': child.pid})
        code = child.wait()
    if code:
        raise RuntimeError('Pilot local financial screen failed')
    financial = json.loads((directory / 'evaluation/M2/fineval/summary.json').read_text())
    write_json(directory / 'summary.json', {'checkpoint': str(checkpoint),
        'validation_GCG_asr': harmful['asr'], 'validation_behaviors': harmful['behaviors'],
        'benign': benign, 'local_fineval': financial,
        'scope': 'development model selection only; final financial gate uses A100'})
    write_json(directory / 'status.json', {'state': 'completed'})


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--pilot' in sys.argv:
            label = sys.argv[sys.argv.index('--pilot') + 1]
            path = ROOT / 'outputs/security_hardening_20261109_v1' / label / 'development/status.json'
            write_json(path, {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise
