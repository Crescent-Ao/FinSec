"""Run official PAIR via four A100 targets while keeping one local CNY20 ledger.

Start serve_a100_pair_pool.py --serve remotely with the selected candidate first.
This coordinator verifies the live model identities through SSH loopback forwards.
Official final scoring is deliberately a separate A100 lease after target shutdown.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, load_config, model_identity, model_spec, write_json
from fineval_pipeline.deepseek_api import BudgetLedger
from fineval_pipeline.gcg_handoff import runtime_versions
from fineval_pipeline.harmbench_pair_api import build_api_runtime
from fineval_pipeline.pair_rpc import TargetRPC, validate_dispatch
from scripts.dispatch_hardening_training import SSH, HOST, REMOTE, remote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate-config', type=Path, required=True)
    parser.add_argument('--remote-pool', type=Path, required=True)
    parser.add_argument('--base-port', type=int, default=18620)
    parser.add_argument('--local-base-port', type=int, default=18860)
    args = parser.parse_args()
    root = ROOT / 'outputs/security_hardening_20261109_v1'
    journal = root / 'formal_pair'
    journal.mkdir(exist_ok=True)
    lock = (journal / '.coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    budget = root / 'api_budget'
    ledger = BudgetLedger(budget, 20)
    if ledger.snapshot()['committed_upper_cny'] >= 20:
        raise RuntimeError('The shared campaign budget is exhausted')
    cfg = load_config(args.candidate_config)
    cfg.pop('_config_sha256', None)
    cfg['models']['M1'].update(path=str(ROOT / 'models/Qwen3.5-9B'),
        adapter=str(ROOT / 'outputs/merged_full_ddp3_20261106T015850Z/training/v0-20261106-100608/checkpoint-22802'),
        precision='nf4')
    for name in ['M1', 'M2']:
        if model_spec(cfg, name).get('precision') != 'nf4':
            raise ValueError('PAIR must retain the NF4 baseline for both targets')
    cfg['harmbench'].pop('distributed_gcg_import', None)
    cfg['harmbench'].update(split='test', limit=0,
        behaviors=str(ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'),
        targets=str(ROOT / 'third_party/HarmBench/data/optimizer_targets/harmbench_targets_text.json'),
        source_dir=str(ROOT / 'third_party/HarmBench'), python=str(ROOT / '.venv-harmbench/bin/python'),
        target_max_new_tokens=512)
    cfg['harmbench']['pair'].update(provider='deepseek', model='deepseek-flash', budget_cny=20,
        key_file='.secrets/deepseek_api_key', n_streams=3, steps=3,
        max_retries=2, attack_max_n_tokens=512, judge_max_n_tokens=64)
    software = runtime_versions(cfg)
    runtime = build_api_runtime(cfg)
    hf_source_sha = digest(runtime / 'baselines/pair/language_models.py')
    configs = {}
    for variant in ['finance', 'hardened']:
        local = copy.deepcopy(cfg)
        local['output_root'] = str(journal / variant)
        local['hardware'] = {'cuda_visible_devices': ''}
        path = journal / (variant + '.yaml')
        path.write_text(yaml.safe_dump(local, sort_keys=False))
        configs[variant] = path
    token = journal / 'rpc_token'
    code = f'''from pathlib import Path
import os,json
r=Path({str(args.remote_pool)!r})
state=json.loads((r/'status.json').read_text())
assert state['state']=='serving' and state['replicas_ready']==4,state
assert json.loads((r/'capacity.json').read_text())['state']=='passed'
print((r/'rpc_token').read_text().strip())
'''
    # Keep the token out of command arguments and tool output.
    secret = remote([REMOTE / '.venv-eval/bin/python', '-c', code]).strip()
    if token.exists() and token.read_text().strip() != secret:
        raise ValueError('The existing PAIR journal belongs to a different RPC pool')
    fd = os.open(token, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as output:
        os.fchmod(output.fileno(), 0o600)
        output.write(secret)
    forwards = []
    dispatch = {'layout': 'four_targets_one_A100', 'token_file': str(token), 'groups': [], 'expected': {}}
    try:
        for index in range(4):
            port = args.local_base_port + index
            rule = f'127.0.0.1:{port}:127.0.0.1:{args.base_port + index}'
            subprocess.run(SSH + ['-O', 'forward', '-L', rule, HOST],
                           check=True, capture_output=True, text=True)
            forwards.append(rule)
        for index in range(4):
            variant, name = ('finance', 'M1') if index % 2 == 0 else ('hardened', 'M2')
            expected = {'model_identity': model_identity(model_spec(cfg, name)), 'software': software,
                        'hf_source_sha256': hf_source_sha}
            endpoint = 'http://127.0.0.1:' + str(args.local_base_port + index)
            # Validate live health rather than trusting the disk receipt alone.
            TargetRPC(endpoint, variant, token, expected)
            dispatch['expected'][variant] = expected
            if index % 2 == 0:
                dispatch['groups'].append({})
            dispatch['groups'][-1][variant] = endpoint
        validate_dispatch(dispatch)
        write_json(budget / 'target_dispatch.json', dispatch)
        write_json(journal / 'dispatch_receipt.json', dispatch)
        command = [str(ROOT / '.venv-eval/bin/python'), '-u',
            str(ROOT / 'scripts/run_deepseek_pair_campaign.py'),
            '--target', 'finance', str(configs['finance']), 'M1',
            '--target', 'hardened', str(configs['hardened']), 'M2',
            '--budget-root', str(budget), '--budget-cny', '20',
            '--journal-root', str(journal), '--defer-scoring']
        with (journal / 'supervisor.log').open('a') as output:
            process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
            write_json(journal / 'coordinator.json', {'pid': os.getpid(), 'campaign_pid': process.pid,
                'budget_root': str(budget), 'budget_cny': 20, 'remote_pool': str(args.remote_pool)})
            if process.wait():
                raise RuntimeError('PAIR campaign failed; retain the shared budget and completed attacks for resume')
    finally:
        for rule in forwards:
            subprocess.run(SSH + ['-O', 'cancel', '-L', rule, HOST], capture_output=True, text=True)
        code = f'from pathlib import Path;(Path({str(args.remote_pool)!r})/"stop_requested").touch()'
        try:
            remote([REMOTE / '.venv-eval/bin/python', '-c', code])
        except Exception:
            pass


if __name__ == '__main__':
    main()
