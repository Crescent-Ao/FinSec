"""A100 search assistance for a fixed disjoint tail of the active320 GCG run."""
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
from fineval_pipeline.core import bind, digest, write_json
from fineval_pipeline.gcg_shards import protocol
from fineval_pipeline.gcg_handoff import runtime_versions
from fineval_pipeline.gpu_lease import acquire_a100_lease
from fineval_pipeline.harmbench_upstream import prepare


def main():
    run = Path(os.environ.get('GCG_ASSIST_RUN', str(ROOT / 'outputs/security_hardening_20261109_v1/formal_selected_gcg_a100_assist'))).resolve()
    lock = (run / '.supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    plan = json.loads((run / 'source_plan.json').read_text())
    cfg = yaml.safe_load((run / 'config.yaml').read_text())
    ids = plan['assignments']['a100']
    bind(run / 'identity', {'task': 'A100 selected-model GCG assistance-v1',
        'source_plan_sha256': digest(run / 'source_plan.json'), 'assigned_ids': ids})
    def publish(state, **extra):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), 'assigned_behaviors': len(ids), 'API_calls': 0, **extra})
    publish('waiting_for_A100_lease')
    lease = acquire_a100_lease('GCG search assistance for active selected model', run / 'gpu_lease.json')
    try:
        directory = run / 'search'
        runtime, models, method, data = prepare(cfg, 'M2', 'GCG', directory)
        context = json.loads((directory / 'run.json').read_text())['context']
        metadata = json.loads((directory / 'attack_summary.json').read_text())
        expected = protocol(context['model'], metadata, context, digest(ROOT / cfg['harmbench']['targets']),
                            runtime_versions(cfg))
        if expected != plan['protocol']:
            raise ValueError('A100 model/data/budget/runtime/software differs from the existing3-card run')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4',
            TOKENIZERS_PARALLELISM='false', GCG_DISABLE_STACK_DUMP='1', HB_SEED='42',
            PYTHONPATH=str(runtime) + os.pathsep + str(ROOT), PYTORCH_ALLOC_CONF='expandable_segments:True')
        with (run / 'capacity.log').open('a') as output:
            child = subprocess.Popen([str(ROOT / '.venv-harmbench/bin/python'), '-u',
                str(ROOT / 'scripts/benchmark_gcg_performance.py'), '--config', str(run / 'config.yaml'),
                '--output', str(run / 'capacity'), '--model', 'M2', '--capacity-only'], cwd=ROOT,
                env=env, stdout=output, stderr=subprocess.STDOUT)
            publish('validating_A100_gradients_and_capacity', child_pid=child.pid)
            if child.wait():
                raise RuntimeError('Inspect A100 gradient/capacity failure; original4090 searches stay running')
        benchmark = json.loads((run / 'capacity/benchmark.json').read_text())
        probe_context = json.loads((run / 'capacity/runtime_inputs/run.json').read_text())['context']
        if (benchmark['status'] != 'passed' or not benchmark['validation']['passed']
                or probe_context['model'] != expected['model_identity']):
            raise ValueError('A100 probe did not verify the nominated model')
        ids_path = directory / 'ids.txt'
        ids_path.write_text('\n'.join(ids) + '\n')
        command = [str(ROOT / '.venv-harmbench/bin/python'), '-u', 'generate_test_cases.py',
            '--method_name', 'GCG', '--experiment_name', 'run', '--method_config_file', str(method),
            '--models_config_file', str(models), '--behaviors_path', str(data),
            '--behavior_ids_subset', str(ids_path), '--save_dir', str(directory / 'test_cases')]
        with (run / 'worker.log').open('a') as output:
            child = subprocess.Popen(command, cwd=runtime, env=env, stdout=output, stderr=subprocess.STDOUT)
            publish('searching_formal_GCG', child_pid=child.pid,
                model_identity=expected['model_identity'], original4090_workers_restarted=False)
            if child.wait():
                raise RuntimeError('A100 helper search failed; preserve partial checkpoints, no automatic restart')
        for key in ids:
            folder = directory / 'test_cases/test_cases_individual_behaviors' / key
            if not all((folder / name).is_file() for name in ['test_cases.json', 'logs.json', 'method_config.json']):
                raise ValueError('A100 helper stopped without every assigned durable case')
        publish('completed', completed=len(ids), model_identity=expected['model_identity'],
            source_adapter_path=cfg['models']['M2']['adapter'])
    finally:
        lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / 'outputs/security_hardening_20261109_v1/formal_selected_gcg_a100_assist/status.json',
            {'state': 'failed', 'pid': os.getpid(), 'error_type': type(error).__name__,
             'reason': str(error), 'API_calls': 0, 'original4090_workers_restarted': False})
        raise
