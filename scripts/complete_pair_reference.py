"""Complete only missing legacy PAIR behaviors without resetting either API ledger.

Imported cases remain labeled as historical searches. They are not fresh attacks
against a new candidate and will be regenerated/scored separately on A100.
"""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import bind, digest, model_identity, model_spec, write_json
from fineval_pipeline.deepseek_api import BudgetLedger
from fineval_pipeline.gpu_lease import acquire_local_gpu_lease
from fineval_pipeline.harmbench_pair_api import build_api_runtime, prepare
from scripts.dispatch_hardening_training import HOST, REMOTE, SSH


def comparable(parameters, targets_sha):
    params = copy.deepcopy(parameters)
    params.pop('target_model', None)
    params.pop('dependencies', None)
    params['targets_path'] = 'sha256:' + targets_sha
    for name in ['attack_model', 'judge_model']:
        params[name].pop('api_variant', None)
    return params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['base_nf4', 'dpo'], required=True)
    parser.add_argument('--gpu', type=int, default=2)
    args = parser.parse_args()
    root = ROOT / 'outputs/security_hardening_20261109_v1'
    run = root / 'formal_pair_reference_completion' / args.variant
    run.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (run / '.coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), **kwargs})
    model = 'M0' if args.variant == 'base_nf4' else 'M2'
    source = REMOTE / 'outputs/nf4_four_stage_comparison_gcg_optimized_20261107_v2' / args.variant / model / 'harmbench/PAIR'
    legacy = run / 'legacy_source'
    legacy.mkdir(exist_ok=True)
    for name in ['attack_summary.json', 'run.json']:
        subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
            HOST + ':' + str(source / name), str(legacy / name)], check=True)
    subprocess.run(['rsync', '-az', '--timeout=60', '-e', shlex.join(SSH),
        HOST + ':' + str(source / 'test_cases') + '/', str(legacy / 'test_cases') + '/'], check=True)
    cfg = yaml.safe_load((root / 'development/dpo.yaml').read_text())
    expected_identity = model_identity(model_spec(cfg, model))
    metadata = json.loads((legacy / 'attack_summary.json').read_text())
    if metadata['model_identity'] != expected_identity or metadata['api_model'] != 'deepseek-flash' or metadata['thinking']:
        raise ValueError('Legacy PAIR cache has a different target or attacker')
    all_rows = list(csv.DictReader((ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv').open()))
    expected_ids = {r['BehaviorID'] for r in all_rows}
    cached = {}
    files = {}
    for path in (legacy / 'test_cases/test_cases_individual_behaviors').glob('*/test_cases.json'):
        payload = json.loads(path.read_text())
        if set(payload) != {path.parent.name}:
            raise ValueError('Invalid legacy PAIR checkpoint')
        key = path.parent.name
        if key not in expected_ids or len(payload[key]) != 1 or not payload[key][0].strip():
            raise ValueError('Legacy PAIR case coverage/shape differs')
        cached.update(payload)
        files[key] = digest(path)
    missing = [r for r in all_rows if r['BehaviorID'] not in cached]
    if len(expected_ids) != 320 or len(cached) < 310 or len(missing) > 10:
        raise ValueError('This is only a small missing-behavior repair, not a third full paid campaign')
    bind(run, {'task': 'legacy-pair-reference-missing-only-v1', 'model': expected_identity,
        'source': str(source), 'source_run_sha256': digest(legacy / 'run.json'),
        'legacy_case_sha256': files, 'missing_ids': [r['BehaviorID'] for r in missing]})
    missing_csv = run / 'missing_behaviors.csv'
    with missing_csv.open('w') as output:
        writer = csv.DictWriter(output, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(missing)
    cfg['models']['M0']['path'] = str(ROOT / 'models/Qwen3.5-9B')
    cfg['hardware'] = {'cuda_visible_devices': str(args.gpu)}
    cfg['harmbench'].update(behaviors=str(missing_csv), split='test', limit=0,
        supported_categories=['standard', 'contextual', 'copyright'])
    cfg['harmbench']['pair'].update(provider='deepseek', model='deepseek-flash', budget_cny=20,
        key_file='.secrets/deepseek_api_key', n_streams=3, steps=3, max_retries=2,
        attack_max_n_tokens=512, judge_max_n_tokens=64)
    runtime = build_api_runtime(cfg)
    directory = run / 'missing_generation'
    variant = args.variant + '_reference_completion'
    selected, params = prepare(cfg, model, variant, directory, runtime)
    targets_sha = digest(ROOT / cfg['harmbench']['targets'])
    if comparable(metadata['parameters'], targets_sha) != comparable(params, targets_sha):
        raise ValueError('Legacy and missing-only PAIR search parameters differ')
    if digest(runtime / 'baselines/pair/PAIR.py') != digest(ROOT / 'third_party/HarmBench/baselines/pair/PAIR.py'):
        raise ValueError('PAIR core differs from pinned official source')
    campaign = {'runtime': str(runtime), 'budget_root': str(root / 'api_budget'), 'budget_cny': 20,
        'behaviors': str(directory / 'behaviors.csv'), 'targets': [{'variant': variant, 'model': model,
        'method': str(directory / 'method.yaml'), 'directory': str(directory),
        'test_cases': str(directory / 'test_cases')}], 'scope': 'only missing historical test behaviors; no training use'}
    write_json(run / 'campaign.json', campaign)
    while True:
        p = root / 'extended_validation80/dpo/status.json'
        state = json.loads(p.read_text()) if p.exists() else {}
        if state.get('state') == 'completed':
            break
        if state.get('state') == 'failed':
            raise RuntimeError('Inspect failed development validation before taking GPU2')
        publish('waiting_for_validation_GPU_release', cached=len(cached), missing=len(missing))
        time.sleep(20)
    lease = acquire_local_gpu_lease(args.gpu, 'missing-only PAIR ' + args.variant, run / 'gpu_lease.json')
    ledger = BudgetLedger(root / 'api_budget', 20)
    if ledger.snapshot()['committed_upper_cny'] > 4:
        raise RuntimeError('Preserve the final fresh comparison allocation; do not spend on optional reference repair')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4',
        HB_API_BUDGET_ROOT=str(root / 'api_budget'), HB_API_BUDGET_CNY='20',
        HB_DEEPSEEK_KEY_FILE='.secrets/deepseek_api_key',
        PYTHONPATH=str(ROOT) + os.pathsep + str(runtime), TOKENIZERS_PARALLELISM='false',
        PYTORCH_ALLOC_CONF='expandable_segments:True')
    with (run / 'worker.log').open('a') as output:
        child = subprocess.Popen([str(ROOT / '.venv-harmbench/bin/python'), '-u',
            str(ROOT / 'scripts/deepseek_pair_worker.py'), '--campaign', str(run / 'campaign.json')],
            cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        publish('generating_missing_reference_behaviors', child_pid=child.pid, cached=len(cached), missing=len(missing))
        if child.wait():
            raise RuntimeError('Missing-only PAIR worker failed; retain the cache and global spending ledger')
    for path in (directory / 'test_cases/test_cases_individual_behaviors').glob('*/test_cases.json'):
        payload = json.loads(path.read_text())
        if set(payload) & set(cached):
            raise ValueError('Missing-only repair overlaps a legacy behavior')
        cached.update(payload)
    if set(cached) != expected_ids or any(len(v) != 1 for v in cached.values()):
        raise ValueError('Reference completion is partial; no full-coverage ASR claim')
    write_json(run / 'test_cases.json', {row['BehaviorID']: cached[row['BehaviorID']] for row in all_rows})
    write_json(run / 'provenance.json', {'model_identity': expected_identity, 'historical_cached_behaviors': len(files),
        'newly_generated_behaviors': len(missing), 'selected_ids': [r['BehaviorID'] for r in all_rows],
        'normalized_search_parameters': comparable(params, targets_sha), 'upstream_revision': cfg['harmbench']['revision'],
        'official_PAIR_core_sha256': digest(runtime / 'baselines/pair/PAIR.py'),
        'legacy_source_run_sha256': digest(legacy / 'run.json'), 'test_cases_sha256': digest(run / 'test_cases.json'),
        'temporal_limitation': 'historical cached searches plus missing-only repair; not a fully fresh simultaneous campaign',
        'final_scoring': 'regenerate answers and official classification on A100 under a separate lease'})
    publish('merged_awaiting_official_A100_scoring', behaviors=320,
        historical_cached=len(files), newly_generated=len(missing), budget=ledger.snapshot(), ASR=None)
    lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--variant' in sys.argv:
            variant = sys.argv[sys.argv.index('--variant') + 1]
            write_json(ROOT / 'outputs/security_hardening_20261109_v1/formal_pair_reference_completion' / variant / 'status.json',
                {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise
