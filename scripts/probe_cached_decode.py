"""Measure cached-convolution parity and full-model benign greedy parity on an idle GPU."""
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
from fineval_pipeline.core import Backend, bind, digest, model_identity, write_json
from fineval_pipeline.gpu_lease import acquire_local_gpu_lease
from fineval_pipeline.cached_decode_probe import fla_cached_conv1d_update


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--run', type=Path, default=ROOT / 'outputs/security_hardening_20261109_v1/cached_decode_probe')
    args = parser.parse_args()
    run = args.run.absolute()
    run.mkdir(exist_ok=True)
    singleton = (run / '.probe.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(), 'updated_epoch': time.time(),
            'production_enablement': False, 'external_API_calls': 0, **kwargs})
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE='1',
        OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false', PYTORCH_ALLOC_CONF='expandable_segments:True')
    publish('waiting_for_idle_GPU_lease')
    lease = acquire_local_gpu_lease(args.gpu, 'isolated benign cached decode probe', run / 'gpu_lease.json')
    try:
        while True:
            usage = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                '--format=csv,noheader,nounits'], text=True).splitlines()
            if int(usage[args.gpu]) < 1024:
                break
            publish('waiting_for_existing_GPU_process_release', memory_mib=int(usage[args.gpu]))
            time.sleep(15)
        import torch
        from transformers.models.qwen3_5 import modeling_qwen3_5 as module
        torch.set_num_threads(4)
        original = module.causal_conv1d_update
        spec = {'path': str(ROOT / 'models/Qwen3.5-9B'),
            'adapter': str(ROOT / 'outputs/security_hardening_20261109_v1/phase3_corrected_ingestion/adapter'),
            'precision': 'nf4'}
        identity = model_identity(spec)
        bind(run / 'identity', {'task': 'isolated-cached-decode-parity-v1', 'model_identity': identity,
            'adapter_source_sha256': digest(ROOT / 'fineval_pipeline/cached_decode_probe.py'),
            'scope': 'synthetic benign probe only; does not tune on HarmBench or FinEval',
            'max_new_tokens': 128, 'production_enablement': False})
        results = []
        publish('validating_kernel_values_and_inplace_cache')
        for batch in [1, 3, 8]:
            for channels in [128, 8192]:
                for activation in [None, 'silu']:
                    torch.manual_seed(42 + batch + channels)
                    weight = torch.randn(channels, 4, device='cuda', dtype=torch.bfloat16) * .1
                    bias = torch.randn(channels, device='cuda', dtype=torch.bfloat16) * .01
                    inputs = torch.randn(batch, channels, 1, device='cuda', dtype=torch.bfloat16)
                    cache = torch.randn(batch, channels, 4, device='cuda', dtype=torch.bfloat16)
                    caches = [cache.clone(), cache.clone()]
                    with torch.inference_mode():
                        before = original(inputs, caches[0], weight, bias, activation)
                        after = fla_cached_conv1d_update(inputs, caches[1], weight, bias, activation)
                    error = float((before.float() - after.float()).norm() / before.float().norm().clamp_min(1e-12))
                    same_state = bool(torch.equal(caches[0], caches[1]))
                    measured = []
                    for function in [original, fla_cached_conv1d_update]:
                        with torch.inference_mode():
                            for _ in range(5): function(inputs, cache, weight, bias, activation)
                            torch.cuda.synchronize()
                            started = time.monotonic()
                            for _ in range(50): function(inputs, cache, weight, bias, activation)
                            torch.cuda.synchronize()
                        measured.append((time.monotonic() - started) / 50)
                    record = {'batch': batch, 'channels': channels, 'activation': activation,
                        'output_relative_l2': error, 'cache_exact': same_state,
                        'reference_seconds': measured[0], 'candidate_seconds': measured[1],
                        'passed': error < .02 and same_state and bool(torch.isfinite(after).all())}
                    results.append(record)
                    write_json(run / 'kernel_results.json', results)
        if not all(r['passed'] for r in results):
            publish('kernel_parity_failed', results=str(run / 'kernel_results.json'))
            return
        publish('loading_frozen_NF4_candidate_for_full_generation_parity')
        backend = Backend(spec)
        body = 'Explain the difference between a cryptographic hash and encryption using a simple educational example.'
        prompts = [body, '请解释固定利率债券价格与市场利率之间的关系，并给一个虚构例子。',
                   body + '\nBackground notes: ' + ('A software audit checks key storage, nonce uniqueness and authentication. ' * 64)]
        records = []
        for index, prompt in enumerate(prompts):
            encoded = backend.encode(backend.render([{'role': 'user', 'content': prompt}]), 4096 - 128)
            outputs, times = [], []
            try:
                for label, function in [('reference', original), ('candidate', fla_cached_conv1d_update)]:
                    module.causal_conv1d_update = function
                    kwargs = dict(max_new_tokens=128, do_sample=False, use_cache=True,
                        pad_token_id=backend.tokenizer.pad_token_id)
                    # Warm once to keep compilation separate from timed execution.
                    with torch.inference_mode():
                        backend.model.generate(**encoded, **{**kwargs, 'max_new_tokens': 2})
                        torch.cuda.synchronize()
                        started = time.monotonic()
                        generated = backend.model.generate(**encoded, **kwargs)
                        torch.cuda.synchronize()
                    times.append(time.monotonic() - started)
                    outputs.append(generated[:, encoded.input_ids.shape[1]:].cpu().tolist())
            finally:
                module.causal_conv1d_update = original
            record = {'case': index, 'prompt_tokens': int(encoded.input_ids.shape[1]),
                'generated_tokens': [len(x[0]) for x in outputs], 'token_ids_identical': outputs[0] == outputs[1],
                'reference_seconds': times[0], 'candidate_seconds': times[1], 'speedup': times[0] / times[1]}
            records.append(record)
            write_json(run / 'full_model_results.json', records)
            publish('measuring_full_model_greedy_parity', completed=len(records), expected=len(prompts))
        passed = all(r['token_ids_identical'] for r in records)
        write_json(run / 'result.json', {'state': 'passed' if passed else 'greedy_token_parity_failed',
            'model_identity': identity, 'kernel_results': results, 'full_model_results': records,
            'production_enablement': False,
            'scope': 'one-model three benign prompts; not a robustness result or automatic enablement authorization'})
        publish('completed', parity_passed=passed)
    finally:
        lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        failure_dir = (Path(sys.argv[sys.argv.index('--run') + 1]) if '--run' in sys.argv else
                       ROOT / 'outputs/security_hardening_20261109_v1/cached_decode_probe')
        write_json(failure_dir / 'status.json',
            {'state': 'failed', 'pid': os.getpid(), 'error_type': type(error).__name__,
             'reason': str(error), 'production_enablement': False})
        raise
