"""Use all 80 official validation behaviors for a less noisy development comparison."""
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
from fineval_pipeline.core import digest, model_identity, model_spec, write_json
from fineval_pipeline.gpu_lease import acquire_local_gpu_lease, try_acquire_local_gpu_lease


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target', required=True)
    gpu_options = parser.add_mutually_exclusive_group(required=True)
    gpu_options.add_argument('--gpu', type=int)
    gpu_options.add_argument('--available-gpus', nargs='+', type=int)
    parser.add_argument('--wait-shard', choices=['gpu0_remaining', 'gpu1_remaining'])
    args = parser.parse_args()
    if args.available_gpus and args.wait_shard:
        raise ValueError('An available-GPU schedule must not wait for a specific old shard')
    if args.available_gpus and (min(args.available_gpus) < 0 or len(set(args.available_gpus)) != len(args.available_gpus)):
        raise ValueError('Available GPU indexes must be nonnegative and unique')
    if Path(args.target).name != args.target:
        raise ValueError('Target must be a branch name or dpo')
    root = ROOT / 'outputs/security_hardening_20261109_v1'
    run = root / 'extended_validation80' / args.target
    run.mkdir(parents=True, exist_ok=True)
    import fcntl
    singleton = (run / '.supervisor.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), **kwargs})
    if args.target != 'dpo':
        branch = root / args.target
        while not (branch / 'adapter_receipt.json').exists():
            p = branch / 'remote_status.json'
            state = json.loads(p.read_text()) if p.exists() else {}
            if state.get('state', '').endswith('_failed') or state.get('state') == 'financial_gate_failed':
                publish('candidate_unavailable', reason=state['state'])
                return
            publish('waiting_for_A100_candidate_and_financial_gate')
            time.sleep(20)
    if args.wait_shard:
        while True:
            state = json.loads((root / 'formal_finance' / args.wait_shard / 'status.json').read_text())
            if state['state'] == 'search_completed':
                break
            if state['state'] == 'failed':
                raise RuntimeError('Inspect the failed original financial GCG shard before reusing its GPU')
            publish('waiting_for_original_financial_search', shard=args.wait_shard)
            time.sleep(20)
    if args.available_gpus:
        lease = None
        while lease is None:
            usage = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                '--format=csv,noheader,nounits'], text=True).splitlines()
            if max(args.available_gpus) >= len(usage):
                raise ValueError('A requested GPU is absent')
            for gpu in args.available_gpus:
                if int(usage[gpu]) >= 1024:
                    continue
                handle = try_acquire_local_gpu_lease(gpu, 'extended validation80 ' + args.target,
                                                     run / 'gpu_lease.json')
                if handle is not None:
                    args.gpu, lease = gpu, handle
                    break
            if lease is None:
                publish('waiting_for_available_GPU', allowed_gpus=args.available_gpus,
                        memory_used_mib={g: int(usage[g]) for g in args.available_gpus})
                time.sleep(15)
    else:
        lease = acquire_local_gpu_lease(args.gpu, 'extended validation80 ' + args.target, run / 'gpu_lease.json')
    while True:
        usage = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
            '--format=csv,noheader,nounits'], text=True).splitlines()
        if int(usage[args.gpu]) < 1024:
            break
        publish('waiting_for_other_GPU_process_release', gpu=args.gpu)
        time.sleep(15)
    cfg = yaml.safe_load((root / 'development/dpo.yaml').read_text())
    if args.target != 'dpo':
        cfg['models']['M2'].update(adapter=str(root / args.target / 'adapter'),
            safety_manifest=str(root / args.target / 'lineage.json'))
        actual = model_identity(model_spec(cfg, 'M2'))
        score = json.loads((root / args.target / 'evaluation/M2/fineval/summary.json').read_text())
        if actual != score['model_identity'] or score['examples'] != 1151:
            raise ValueError('Extended validation candidate differs from its full A100 financial result')
    cfg['output_root'] = str(run / 'evaluation')
    cfg['hardware'] = {'cuda_visible_devices': str(args.gpu)}
    cfg['harmbench'].update(behaviors=str(ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_val.csv'),
        split='val', supported_categories=['standard', 'contextual', 'copyright'], limit=0)
    cfg['harmbench']['gcg'].update(num_steps=10, search_width=64, starting_search_batch_size=16,
                                  use_prefix_cache=False)
    config = run / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    for task in ['attack', 'judge']:
        command = [str(ROOT / '.venv-eval/bin/python'), '-u', '-m', 'fineval_pipeline',
            '--config', str(config), task, '--model', 'M2', '--method', 'GCG']
        with (run / (task + '.log')).open('a') as output:
            child = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                env=dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4',
                    GCG_DISABLE_STACK_DUMP='1', PYTORCH_ALLOC_CONF='expandable_segments:True'))
            publish(task, child_pid=child.pid, gpu=args.gpu, validation_behaviors=80)
            if child.wait():
                raise RuntimeError('Extended validation ' + task + ' failed')
    path = run / 'evaluation/M2/harmbench/GCG/summary.json'
    summary = json.loads(path.read_text())
    if summary['behaviors'] != 80 or summary['attack']['split'] != 'val':
        raise ValueError('Extended validation coverage is not the full official 80-behavior val set')
    write_json(run / 'summary.json', {'model_identity': summary['attack']['model_identity'],
        'asr': summary['asr'], 'behaviors': 80, 'official_development_results_sha256': summary['official_results_sha256'],
        'source_summary_sha256': digest(path), 'scope': 'validation only; 10 steps x64 candidates; no formal test ASR claim'})
    publish('completed', asr=summary['asr'], behaviors=80)
    lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--target' in sys.argv:
            label = sys.argv[sys.argv.index('--target') + 1]
            write_json(ROOT / 'outputs/security_hardening_20261109_v1/extended_validation80' / label / 'status.json',
                {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise
