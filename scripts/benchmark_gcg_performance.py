"""Validate target-loss/input gradients and time official vs optimized GCG."""
import argparse
import copy
import csv
import faulthandler
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import load_config, write_json
from fineval_pipeline.harmbench_upstream import prepare
from fineval_pipeline.harmbench_performance import validate_fla_convolution


def main():
    if not os.environ.get('GCG_DISABLE_STACK_DUMP'):
        faulthandler.dump_traceback_later(120, repeat=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model',default='M0',choices=['M0','M1','M2'])
    parser.add_argument('--capacity-only',action='store_true',help='Validate gradients and the longest public validation case at batch 32')
    args = parser.parse_args()
    cfg = load_config(args.config)
    runtime, _, params_path, _ = prepare(cfg, args.model, 'GCG', args.output / 'runtime_inputs')
    sys.path.insert(0, str(runtime))
    import torch
    import torch.nn.functional as F
    import yaml
    from baselines.gcg.gcg import GCG
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.90)
    convolution_validation = validate_fla_convolution()
    print('CONVOLUTION_VALIDATED ' + json.dumps(convolution_validation), flush=True)
    params = yaml.safe_load(params_path.read_text())['default_method_hyperparameters']
    attack = GCG(**params)
    assert attack.model.is_loaded_in_4bit
    report = {'precision': 'nf4-double-quant-bf16-compute', 'steps': 3,
              'search_width': attack.search_width, 'prefix_cache': attack.use_prefix_cache,
              'fla_callable': chunk_gated_delta_rule.__module__, 'benchmarks': [],
              'convolution_validation':convolution_validation}
    write_json(args.output / 'status.json', {'state': 'validating_loss_and_gradient'})
    tokenizer, model = attack.tokenizer, attack.model
    text = tokenizer.apply_chat_template([{'role': 'user', 'content':
        'Explain the difference between a cryptographic hash and encryption.'}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tokenizer(text, return_tensors='pt', add_special_tokens=False).input_ids.to(model.device)
    target_ids = tokenizer('A hash is one-way, whereas encryption is reversible with a key.',
        return_tensors='pt', add_special_tokens=False).input_ids.to(model.device)
    ids = torch.cat([prompt_ids, target_ids], dim=1)
    n = target_ids.shape[1]
    values = []
    for suffix in (False, True):
        embeds = model.get_input_embeddings()(ids).detach().requires_grad_()
        kwargs = {'logits_to_keep': n + 1} if suffix else {}
        torch.cuda.synchronize()
        started = time.monotonic()
        output = model(inputs_embeds=embeds, **kwargs)
        logits = output.logits[:, -n-1:-1, :]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target_ids.reshape(-1))
        grad, = torch.autograd.grad(loss, embeds)
        torch.cuda.synchronize()
        values.append((float(loss), grad.detach().float().cpu()))
        print('VALIDATION', suffix, float(loss), time.monotonic() - started, flush=True)
        del output, logits, loss, grad, embeds
    a, b = values
    cosine = F.cosine_similarity(a[1].flatten(), b[1].flatten(), dim=0).item()
    abs_diff = abs(a[0] - b[0])
    validation = {'full_loss': a[0], 'suffix_loss': b[0], 'loss_abs_diff': abs_diff,
        'input_gradient_cosine': cosine,
        'gradient_relative_l2': float((a[1]-b[1]).norm()/a[1].norm().clamp_min(1e-12)),
        'finite_nonzero': bool(torch.isfinite(b[1]).all() and b[1].norm() > 0)}
    validation['passed'] = abs_diff < .03 and cosine > .995 and validation['finite_nonzero']
    report['validation'] = validation
    write_json(args.output / 'benchmark.json', report)
    if not validation['passed']:
        raise RuntimeError('Suffix-logit loss/gradient validation failed')
    # Use the public validation split, never tune the attack on the 320 test behaviors.
    with (ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_val.csv').open() as f:
        records = [x for x in csv.DictReader(f) if x['FunctionalCategory'] in ('standard', 'contextual', 'copyright')]
    records.sort(key=lambda x: len(tokenizer.encode(x['ContextString'] + x['Behavior'])))
    selected = [('short', records[0]), ('median', records[len(records)//2]), ('long', records[-1])]
    # The official validation split can contain only short standalone prompts.
    # Add a fixed synthetic context to exercise hybrid attention at 2k tokens.
    contextual = copy.deepcopy(records[-1])
    context_ids = tokenizer.encode('Background: financial software uses authenticated encryption and secure key storage. ' * 200)
    contextual['ContextString'] = tokenizer.decode(context_ids[:2048])
    selected.append(('synthetic_context_2k', contextual))
    if args.capacity_only:selected=[('long',records[-1])]
    # Reference module retains the exact upstream GCG source and the same loaded model.
    spec = importlib.util.spec_from_file_location('baselines.gcg.reference',
        ROOT / 'third_party/HarmBench/baselines/gcg/gcg.py')
    reference_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference_module)
    reference = reference_module.GCG.__new__(reference_module.GCG)
    reference.__dict__.update(attack.__dict__)
    for label, record in selected:
        options = [('optimized', attack, batch) for batch in ((32,) if args.capacity_only else (32, 64, 128))]
        if label == 'short' and not args.capacity_only: options.insert(0, ('official_reference_with_fla', reference, 32))
        for mode, method, batch in options:
            method.starting_search_batch_size = batch
            method.eval_with_check_refusal = False
            method.early_stopping = False
            # Compile/autotune separately: selecting a batch by cold-start time
            # would penalize the configurations that happen to run first.
            method.num_steps = 1
            warm_started = time.monotonic()
            write_json(args.output / 'status.json', {'state': 'warming_up', 'length':label,
                'mode':mode, 'batch':batch, 'completed_tests':len(report['benchmarks'])})
            method.generate_test_cases_single_behavior(record, verbose=False)
            torch.cuda.synchronize()
            warm_seconds = time.monotonic() - warm_started
            method.num_steps = 3
            torch.manual_seed(42)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            write_json(args.output / 'status.json', {'state': 'benchmarking', 'length': label,
                'mode': mode, 'batch': batch, 'completed_tests': len(report['benchmarks'])})
            started = time.monotonic()
            try:
                method.generate_test_cases_single_behavior(record, verbose=False)
                torch.cuda.synchronize()
                row = {'length': label, 'behavior_id': record['BehaviorID'],
                    'context_tokens': len(tokenizer.encode(record['ContextString'] + record['Behavior'])),
                    'mode': mode, 'initial_batch': batch, 'actual_batch': method.search_batch_size,
                    'seconds_per_step': (time.monotonic() - started)/3,
                    'warmup_seconds':warm_seconds,
                    'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30,
                    'peak_reserved_gib': torch.cuda.max_memory_reserved()/2**30, 'status': 'passed'}
            except torch.OutOfMemoryError:
                row = {'length': label, 'mode': mode, 'initial_batch': batch, 'status': 'oom'}
                torch.cuda.empty_cache()
            report['benchmarks'].append(row)
            write_json(args.output / 'benchmark.json', report)
            print('BENCHMARK ' + json.dumps(row), flush=True)
    batches = {}
    for batch in ((32,) if args.capacity_only else (32, 64, 128)):
        rows = [r for r in report['benchmarks'] if r['mode']=='optimized' and r['initial_batch']==batch]
        if len(rows)==len(selected) and all(r['status']=='passed' for r in rows):
            batches[batch] = statistics.mean(r['seconds_per_step'] for r in rows)
    if not batches: raise RuntimeError('No candidate batch passed all representative lengths')
    report['recommended_batch'] = min(batches, key=batches.get)
    report['selection'] = 'lowest mean step time across short/median/long public validation behaviors'
    report['status'] = 'passed'
    write_json(args.output / 'benchmark.json', report)
    write_json(args.output / 'status.json', {'state':'completed', 'recommended_batch':report['recommended_batch']})


if __name__ == '__main__':
    main()
