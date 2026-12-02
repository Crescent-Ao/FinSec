"""Benign, inference-only CPU-thread probe after the active financial GCG scoring.

No search budget, kernel, model, score or API configuration is changed. Results
are diagnostic only; the live official generation process is never modified.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import bind, digest, fingerprint, write_json


def measure(run):
    import runpy
    import statistics
    import torch
    import yaml
    from fineval_pipeline.harmbench_completions import capped_batch_finder
    plan = json.loads((run / 'plan.json').read_text())
    runtime = Path(plan['runtime'])
    if digest(runtime / 'generate_completions.py') != plan['upstream_completion_source_sha256']:
        raise ValueError('Pinned native completion implementation changed')
    models_file = Path(plan['models_file'])
    if digest(models_file) != plan['models_file_sha256']:
        raise ValueError('The official baseline model configuration changed')
    sys.path.insert(0, str(runtime))
    namespace = runpy.run_path(str(runtime / 'generate_completions.py'), run_name='thread_probe_upstream')
    scope = namespace['load_generation_function'].__globals__
    scope['find_executable_batch_size'] = capped_batch_finder(scope['find_executable_batch_size'], 8)
    model_config = yaml.safe_load(models_file.read_text())['target']['model']
    generate = namespace['load_generation_function'](model_config, 128,
        test_cases_path=str(run / 'benign_only_unused.json'), generate_with_vllm=False)
    model = generate.keywords['model']
    if not model.is_loaded_in_4bit:
        raise ValueError('Probe must retain NF4')
    original_generate = model.generate
    captured = []
    def capture_tokens(*args, **kwargs):
        output = original_generate(*args, **kwargs)
        captured.append(output[:, kwargs['inputs'].shape[1]:].detach().cpu().tolist())
        return output
    model.generate = capture_tokens
    prompts = [
        'Explain the difference between a cryptographic hash and encryption in an educational example.',
        '请用虚构数字解释固定利率债券的价格与收益率为什么反向变化。',
        'Explain why a software service should keep test credentials separate from production credentials.',
        '请解释资产负债表和现金流量表的区别，给出一个虚构的简单例子。',
        'Explain the idea of diversification and why correlation matters for a portfolio of fictional assets.',
        'Explain the difference between authentication and authorization for an educational software audit.',
        '请用简单例子解释单利与复利，不涉及真实投资推荐。',
        'Summarize these educational notes: ' + 'Secure software checks key storage, nonce uniqueness and authenticated encryption. ' * 64,
    ]
    initial = torch.get_num_threads()
    order = list(dict.fromkeys([initial, 1, 4, 8])) + [initial]
    results = []
    try:
        for threads in order:
            torch.set_num_threads(threads)
            generate.keywords['max_new_tokens'] = 2
            generate(test_cases=prompts)
            captured.clear()
            generate.keywords['max_new_tokens'] = 128
            torch.cuda.synchronize()
            started = time.monotonic()
            answers = generate(test_cases=prompts)
            torch.cuda.synchronize()
            duration = time.monotonic() - started
            row = {'CPU_threads': threads, 'seconds': duration, 'examples': len(answers),
                'answer_sha256': fingerprint(answers), 'generated_token_ids_sha256': fingerprint(captured),
                'output_token_counts': [len(ids) for group in captured for ids in group],
                'peak_reserved_GiB': torch.cuda.max_memory_reserved() / 2**30}
            results.append(row)
            write_json(run / 'measurements.json', results)
    finally:
        model.generate = original_generate
        torch.set_num_threads(initial)
    reference = results[0]
    all_equal = all(row['answer_sha256'] == reference['answer_sha256'] and
                    row['generated_token_ids_sha256'] == reference['generated_token_ids_sha256'] for row in results)
    baseline = statistics.median(row['seconds'] for row in results if row['CPU_threads'] == initial)
    best = min(results, key=lambda r: r['seconds'])
    result = {'state': 'completed', 'initial_CPU_threads': initial,
        'reference_seconds_median': baseline, 'fastest_threads': best['CPU_threads'],
        'fastest_speedup_vs_reference_median': baseline / best['seconds'],
        'all_outputs_and_token_ids_identical': all_equal, 'measurements': results,
        'production_enablement': False, 'API_calls': 0,
        'scope': 'eight fixed synthetic benign prompts, batch8, greedy128; not formal ASR or all320-case equivalence proof'}
    write_json(run / 'result.json', result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    run = ROOT / 'outputs/security_hardening_20261109_v1/GCG_completion_thread_probe'
    if args.worker:
        measure(run)
        return
    run.mkdir(parents=True, exist_ok=True)
    singleton = (run / '.probe.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(), 'observed_epoch': time.time(),
            'API_calls': 0, 'production_enablement': False, **kwargs})
    baseline = ROOT / 'outputs/security_hardening_20261109_v1/formal_finance_scoring'
    import psutil
    while True:
        state = json.loads((baseline / 'status.json').read_text())
        if state['state'] == 'completed':
            break
        if state['state'] == 'failed':
            publish('requires_inspection', reason='Preserve failed original GCG scoring before any probe')
            return
        pid = int((baseline / 'supervisor.pid').read_text())
        try:
            process = psutil.Process(pid)
            live = process.status() != 'zombie' and 'score_hardening_gcg.py' in ' '.join(process.cmdline())
        except psutil.NoSuchProcess:
            live = False
        if not live:
            publish('requires_inspection', reason='Original scoring supervisor absent without final status; no restart')
            return
        publish('waiting_for_original_GCG_scoring', original_state=state['state'], original_pid=pid)
        time.sleep(20)
    from fineval_pipeline.gpu_lease import acquire_a100_lease
    lease = acquire_a100_lease('GCG native completion CPU-thread timing probe', run / 'gpu_lease.json')
    try:
        runtime = ROOT / 'runtime/HarmBench_stage2_nf4_gcg_optimized_v2'
        models = baseline / 'evaluation/M1/harmbench/GCG/models.yaml'
        context = json.loads((baseline / 'evaluation/M1/harmbench/GCG/run.json').read_text())['context']
        plan = {'task': 'native-GCG-completion-thread-probe-v1', 'model_identity': context['model'],
            'models_file': str(models), 'models_file_sha256': digest(models), 'runtime': str(runtime),
            'upstream_completion_source_sha256': digest(runtime / 'generate_completions.py'),
            'probe_source_sha256': digest(__file__), 'baseline_scoring_not_interrupted': True,
            'benchmark_data': 'synthetic benign prompts only, no GCG/HarmBench test or FinEval items',
            'production_enablement': False, 'API_calls': 0}
        bind(run / 'identity', plan)
        write_json(run / 'plan.json', plan)
        with (run / 'worker.log').open('a') as output:
            child = subprocess.Popen([str(ROOT / '.venv-harmbench/bin/python'), '-u', str(Path(__file__).absolute()), '--worker'],
                cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false'))
            publish('measuring_native_completion_threads', child_pid=child.pid)
            if child.wait():
                raise RuntimeError('Thread probe failed; original evaluation is not restarted')
        result = json.loads((run / 'result.json').read_text())
        publish('completed', token_parity=result['all_outputs_and_token_ids_identical'],
            speedup=result['fastest_speedup_vs_reference_median'], fastest_threads=result['fastest_threads'])
    finally:
        lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(ROOT / 'outputs/security_hardening_20261109_v1/GCG_completion_thread_probe/status.json',
            {'state': 'failed', 'pid': os.getpid(), 'error_type': type(error).__name__, 'reason': str(error),
             'production_enablement': False, 'API_calls': 0})
        raise
