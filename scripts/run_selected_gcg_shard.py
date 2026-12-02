"""Run one leased, identity-checked GCG shard of a nominated safety model."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json
from fineval_pipeline.gcg_shards import protocol
from fineval_pipeline.gpu_lease import acquire_local_gpu_lease
from fineval_pipeline.harmbench_upstream import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True, choices=[0, 1, 2])
    args = parser.parse_args()
    run = args.run.absolute()
    directory = run / ('gpu' + str(args.gpu))
    directory.mkdir(exist_ok=True)
    lock = (directory / '.worker.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (directory / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(directory / 'status.json', {'state': state, 'supervisor_pid': os.getpid(),
            'updated_epoch': time.time(), 'gpu': args.gpu, **kwargs})
    publish('waiting_for_GPU_lease')
    lease = acquire_local_gpu_lease(args.gpu, 'selected model formal GCG', directory / 'gpu_lease.json')
    try:
        while True:
            usage = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                '--format=csv,noheader,nounits'], text=True).splitlines()
            if int(usage[args.gpu]) < 1024:
                break
            publish('waiting_for_original_GPU_worker_release', memory_mib=int(usage[args.gpu]))
            time.sleep(15)
        plan = json.loads((run / 'source_plan.json').read_text())
        cfg = yaml.safe_load((run / 'config.yaml').read_text())
        cfg['hardware'] = {'cuda_visible_devices': str(args.gpu)}
        runtime, models, method, data = prepare(cfg, 'M2', 'GCG', directory)
        context = json.loads((directory / 'run.json').read_text())['context']
        metadata = json.loads((directory / 'attack_summary.json').read_text())
        if protocol(context['model'], metadata, context, digest(cfg['harmbench']['targets']),
                    plan['protocol']['software']) != plan['protocol']:
            raise ValueError('Selected model GCG shard has a different identity or protocol')
        ids = plan['assignments']['gpu' + str(args.gpu)]
        ids_path = directory / 'ids.txt'
        ids_path.write_text('\n'.join(ids) + '\n')
        command = [str(ROOT / '.venv-harmbench/bin/python'), '-u', 'generate_test_cases.py',
            '--method_name', 'GCG', '--experiment_name', 'run', '--method_config_file', str(method),
            '--models_config_file', str(models), '--behaviors_path', str(data),
            '--behavior_ids_subset', str(ids_path), '--save_dir', str(directory / 'test_cases')]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE='1',
            OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', GCG_DISABLE_STACK_DUMP='1',
            HB_SEED=str(cfg['harmbench']['seed']), PYTHONPATH=str(runtime) + os.pathsep + str(ROOT),
            PYTORCH_ALLOC_CONF='expandable_segments:True')
        with (directory / 'worker.log').open('a') as output:
            child = subprocess.Popen(command, cwd=runtime, env=env, stdout=output, stderr=subprocess.STDOUT)
            publish('searching', child_pid=child.pid, assigned_behaviors=len(ids))
            code = child.wait()
        publish('search_completed' if not code else 'failed', returncode=code,
                assigned_behaviors=len(ids), child_pid=child.pid)
        if code:
            raise RuntimeError('Selected model GCG shard failed; completed checkpoints retained')
    finally:
        lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--run' in sys.argv and '--gpu' in sys.argv:
            directory = Path(sys.argv[sys.argv.index('--run') + 1]) / ('gpu' + sys.argv[sys.argv.index('--gpu') + 1])
            write_json(directory / 'status.json', {'state': 'failed', 'error_type': type(error).__name__,
                'reason': str(error), 'supervisor_pid': os.getpid()})
        raise
