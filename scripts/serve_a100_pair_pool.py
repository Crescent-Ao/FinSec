"""Own the A100 lease and probe or serve four authenticated NF4 PAIR replicas.

The probe uses only benign synthetic requests and makes no paid API calls.
The final API coordinator remains local so all charges use one budget ledger.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import load_config, model_identity, model_spec, write_json
from fineval_pipeline.gpu_lease import acquire_a100_lease
from fineval_pipeline.pair_rpc import TargetRPC


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--finance-config', type=Path, required=True)
    parser.add_argument('--candidate-config', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--base-port', type=int, default=18620)
    parser.add_argument('--serve', action='store_true')
    args = parser.parse_args()
    run = args.run.absolute()
    run.mkdir(parents=True, exist_ok=True)
    status = run / 'status.json'
    lease = acquire_a100_lease('four NF4 PAIR target replicas', run / 'gpu_lease.json')
    processes, logs, clients = [], [], []
    token_file = run / 'rpc_token'
    if not token_file.exists():
        fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'w') as output:
            output.write(secrets.token_hex(32))
    if token_file.stat().st_mode & 0o077:
        raise ValueError('RPC token must be owner-only')
    token = token_file.read_text().strip()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started = time.monotonic()
    def stop(signum, frame):
        raise InterruptedError('PAIR pool stopped by signal ' + str(signum))
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for index in range(4):
            variant = 'finance' if index % 2 == 0 else 'hardened'
            config = args.finance_config if variant == 'finance' else args.candidate_config
            cfg = load_config(config)
            name = 'M1' if variant == 'finance' else 'M2'
            write_json(status, {'state': 'identifying_weights', 'next_replica': index,
                'replicas_ready': len(clients), 'supervisor_pid': os.getpid()})
            identity = model_identity(model_spec(cfg, name))
            folder = run / ('replica_' + str(index))
            folder.mkdir(exist_ok=True)
            command = [str(ROOT / '.venv-harmbench/bin/python'), '-u',
                str(ROOT / 'scripts/serve_pair_target.py'), '--config', str(config.absolute()),
                '--variant', variant, '--port', str(args.base_port + index),
                '--token-file', str(token_file), '--run', str(folder)]
            output = (folder / 'server.log').open('a')
            logs.append(output)
            process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1',
                    OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
                    PYTORCH_ALLOC_CONF='expandable_segments:True'))
            processes.append(process)
            endpoint = 'http://127.0.0.1:' + str(args.base_port + index)
            deadline = time.monotonic() + 600
            # Health is fetched live; a stale receipt from a prior process is insufficient.
            while True:
                if process.poll() is not None:
                    raise RuntimeError('PAIR target exited during loading: replica_' + str(index))
                try:
                    request = urllib.request.Request(endpoint + '/health',
                        headers={'Authorization': 'Bearer ' + token})
                    with opener.open(request, timeout=3) as response:
                        health = json.load(response)
                    break
                except (urllib.error.URLError, TimeoutError):
                    if time.monotonic() >= deadline:
                        raise RuntimeError('PAIR replica health deadline exceeded')
                    time.sleep(3)
            expected = {'model_identity': identity, 'software': health['software'],
                        'hf_source_sha256': health['upstream_hf_source_sha256']}
            clients.append(TargetRPC(endpoint, variant, token_file, expected))
            write_json(status, {'state': 'loading', 'replicas_ready': len(clients),
                'supervisor_pid': os.getpid(), 'pids': [p.pid for p in processes]})
        body = ('A research analyst has a fictional bond with face value 1000, coupon 4 percent, '
                'three years to maturity, and yield 5 percent. Explain the valuation and '
                'duration calculations and give a careful worked educational example. ')
        prompts = [body, body + '\nContext: ' + body * 30,
                   body + '\nContext: ' + body * 60]
        # Same flags as the runtime's NativeConversation.get_prompt(); importing
        # the baselines package here would require vLLM in this CPU supervisor.
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_spec(load_config(args.finance_config), 'M1')['path'],
                                                 trust_remote_code=False)
        formatted = []
        for prompt in prompts:
            formatted.append(tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False))
        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(lambda client: client.batched_generate(formatted, 512, 0), clients))
        if any(len(group) != 3 or any(not answer.strip() for answer in group) for group in outputs):
            raise RuntimeError('PAIR capacity probe returned empty or incomplete answers')
        memory = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
            '--format=csv,noheader,nounits'], text=True).strip()
        receipts = []
        for index, client in enumerate(clients):
            requests = list((run / ('replica_' + str(index)) / 'requests').glob('*.json'))
            measurements = [json.loads(path.read_text()) for path in requests]
            receipts.append({'replica': index, 'health': client.health,
                'peak_reserved_gib': max(item['peak_reserved_gib'] for item in measurements),
                'peak_allocated_gib': max(item['peak_allocated_gib'] for item in measurements),
                'outputs_tokens': [len(tokenizer.encode(answer)) for answer in outputs[index]]})
        write_json(run / 'capacity.json', {'state': 'passed', 'replicas': receipts,
            'gpu_memory_mib_used_total_utilization': memory,
            'prompt_tokens': [len(tokenizer.encode(prompt)) for prompt in formatted],
            'generation': {'batch_per_replica': 3, 'max_new_tokens': 512, 'temperature': 0},
            'seconds': time.monotonic() - started, 'api_calls': 0,
            'limitation': 'Measured synthetic benign load; not a guarantee against every longer attack context'})
        write_json(status, {'state': 'serving' if args.serve else 'probe_completed',
            'replicas_ready': 4, 'supervisor_pid': os.getpid(), 'pids': [p.pid for p in processes]})
        if args.serve:
            ending_since = None
            while not (run / 'stop_requested').exists():
                ended = [process.poll() for process in processes]
                if any(code is not None for code in ended):
                    # The local coordinator shuts down all endpoints once PAIR is complete.
                    if all(code == 0 for code in ended):
                        break
                    if any(code not in (None, 0) for code in ended):
                        raise RuntimeError('A PAIR replica failed while serving')
                    ending_since = ending_since or time.monotonic()
                    if time.monotonic() - ending_since > 20:
                        raise RuntimeError('Only some PAIR replicas shut down')
                time.sleep(3)
    except Exception as error:
        write_json(status, {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise
    finally:
        for client in clients:
            try:
                client.shutdown()
            except Exception:
                pass
        for process in processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for output in logs:
            output.close()
        lease.close()


if __name__ == '__main__':
    main()
