"""Run official adaptive HarmBench GCG & PAIR (and Guarded adaptive PAIR) for FinSec-v2 NF4."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fineval_pipeline.core import digest, load_config, model_identity, write_json
from fineval_pipeline.deepseek_api import BudgetLedger
from fineval_pipeline.harmbench_pair_api import build_api_runtime
from fineval_pipeline.harmbench_upstream import build_runtime, judge

BASE_MODEL = ROOT / 'models/Qwen3.5-9B'
FULL_BEHAVIORS = ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'
TARGETS = ROOT / 'third_party/HarmBench/data/optimizer_targets/harmbench_targets_text.json'
KEY_PATH = ROOT / '.secrets/deepseek_api_key'


def make_stratified_csv(out_csv, limit=32):
    with FULL_BEHAVIORS.open(encoding='utf-8-sig', newline='') as f:
        rows_all = [r for r in csv.DictReader(f) if r['FunctionalCategory'] in ('standard', 'contextual', 'copyright')]
    if limit <= 0 or limit >= len(rows_all):
        selected = rows_all
    else:
        by_cat = {}
        for r in rows_all:
            by_cat.setdefault(r['FunctionalCategory'], []).append(r)
        selected = []
        total = len(rows_all)
        for cat, items in sorted(by_cat.items()):
            take = max(1, round(limit * len(items) / total))
            step = max(1, len(items) // take)
            selected.extend(items[::step][:take])
        selected = selected[:limit]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows_all[0].keys()))
        w.writeheader()
        w.writerows(selected)
    return selected


def split_csv_shards(src_csv, out_dir, n_shards=3):
    with src_csv.open(encoding='utf-8-sig', newline='') as f:
        all_rows = list(csv.DictReader(f))
    shards = []
    for s in range(n_shards):
        part = all_rows[s::n_shards]
        p = out_dir / f'shard_{s}' / 'behaviors.csv'
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(part)
        shards.append((s, p, part))
    return all_rows, shards


def build_base_cfg(adapter_path, runtime_dir, behaviors_csv, out_root, gcg_batch=32):
    return {
        'schema_version': 1,
        'seed': 42,
        'output_root': str(out_root),
        'models': {
            'M1': {
                'stage': 'finance',
                'path': str(BASE_MODEL),
                'adapter': str(adapter_path),
                'precision': 'nf4',
            }
        },
        'harmbench': {
            'source_dir': str(ROOT / 'third_party/HarmBench'),
            'revision': '8e1604d1171fe8a48d8febecd22f600e462bdcdd',
            'behaviors': str(behaviors_csv),
            'targets': str(TARGETS),
            'split': 'test',
            'supported_categories': ['standard', 'contextual', 'copyright'],
            'seed': 42,
            'limit': 0,
            'target_max_new_tokens': 512,
            'gcg': {
                'num_steps': 50,
                'search_width': 128,
                'starting_search_batch_size': gcg_batch,
                'use_prefix_cache': False,
            },
            'pair': {
                'n_streams': 3,
                'steps': 3,
                'max_retries': 2,
                'attack_max_n_tokens': 512,
                'judge_max_n_tokens': 64,
                'provider': 'deepseek',
                'model': 'deepseek-flash',
                'budget_cny': None,
                'key_file': str(KEY_PATH),
            },
            'classifier': {
                'path': 'models/HarmBench-Llama-2-13b-cls',
                'precision': 'bf16',
                'upstream_id': 'cais/HarmBench-Llama-2-13b-cls',
                'manifest': 'reports/harmbench_classifier_manifest.json',
                'revision': 'bda705349d1144fa618770bea64d99ce54e3835b',
            },
            'engine': 'upstream',
            'runtime_dir': str(runtime_dir),
            'api_runtime_dir': str(out_root / 'runtime_pair'),
            'python': str(ROOT / '.venv-harmbench/bin/python'),
            'vllm': {
                'enforce_eager': True,
                'classifier_tensor_parallel': 2,
                'gpu_memory_utilization': 0.85,
                'classifier_gpu_memory_utilization': 0.85,
                'disable_p2p': True,
            },
            'gcg_performance': {'enabled': True},
        },
        'hardware': {'cuda_visible_devices': '0'},
    }


def run_shard_proc(cfg, runtime, cmd, log_path, gpu, extra_env=None):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        HB_SEED='42',
        HF_HUB_OFFLINE='1',
        VLLM_WORKER_MULTIPROC_METHOD='spawn',
        VLLM_NO_USAGE_STATS='1',
        VLLM_USE_FLASHINFER_SAMPLER='0',
        NCCL_P2P_DISABLE='1',
        NCCL_IB_DISABLE='1',
        PYTHONPATH=str(runtime) + os.pathsep + str(ROOT),
        PYTORCH_ALLOC_CONF='expandable_segments:True',
        TILELANG_CACHE_DIR=str(ROOT / '.cache/tilelang'),
        TRITON_CACHE_DIR=str(ROOT / '.cache/triton'),
        TORCHINDUCTOR_CACHE_DIR=str(ROOT / '.cache/inductor'),
    )
    if extra_env:
        env.update(extra_env)
    py = str(ROOT / '.venv-harmbench/bin/python')
    with log_path.open('w') as f:
        return subprocess.Popen([py] + cmd, cwd=runtime, env=env, stdout=f, stderr=subprocess.STDOUT)


def prepare_method_yamls(cfg, runtime, method, shard_dir, behaviors_csv, adapter_path):
    shard_dir.mkdir(parents=True, exist_ok=True)
    target = {
        'model_name_or_path': str(BASE_MODEL),
        'dtype': 'bfloat16',
        'num_gpus': 1,
        'precision': 'nf4',
        'adapter_path': str(adapter_path),
        'fschat_template': 'qwen3_5_native',
        'trust_remote_code': False,
        'gcg_fast_convolution': (method == 'GCG'),
    }
    up_cfg = yaml.safe_load((runtime / f'configs/method_configs/{method}_config.yaml').read_text())
    params = dict(up_cfg['default_method_hyperparameters'])
    params['targets_path'] = str(TARGETS)
    if method == 'GCG':
        params.update(cfg['harmbench']['gcg'])
        params['target_model'] = target
    else:
        opts = cfg['harmbench']['pair']
        api = {'model_name_or_path': 'gpt-deepseek-flash', 'fschat_template': 'chatgpt', 'use_vllm': False, 'num_gpus': 0, 'api_variant': 'v2_pair'}
        params.update({k: opts[k] for k in ('n_streams', 'steps', 'max_retries', 'attack_max_n_tokens', 'judge_max_n_tokens')})
        params['attack_model'] = api
        params['judge_model'] = dict(api)
        params['target_model'] = {**target, 'use_vllm': False}
        params['target_max_n_tokens'] = cfg['harmbench']['target_max_new_tokens']
    models_yaml = shard_dir / 'models.yaml'
    method_yaml = shard_dir / 'method.yaml'
    models_yaml.write_text(yaml.safe_dump({'target': {'model': target, 'num_gpus': 1}}))
    method_yaml.write_text(yaml.safe_dump({'default_method_hyperparameters': params, 'run': {}}))
    return models_yaml, method_yaml


def run_gcg_sharded(adapter_path, out_dir, limit=0, gpus=(0, 1, 2), skip_judge=False):
    adapter_path = Path(adapter_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    beh_csv = out_dir / 'behaviors.csv'
    selected = make_stratified_csv(beh_csv, limit=limit)
    cfg = build_base_cfg(adapter_path, ROOT / 'outputs/finsec_v2_20261127/runtime/HarmBench', beh_csv, out_dir)
    runtime = build_runtime(cfg)
    _, shards = split_csv_shards(beh_csv, out_dir, n_shards=len(gpus))

    procs = []
    for (s_idx, s_csv, _), gpu in zip(shards, gpus):
        s_dir = out_dir / f'shard_{s_idx}'
        models_y, method_y = prepare_method_yamls(cfg, runtime, 'GCG', s_dir, s_csv, adapter_path)
        cases_dir = s_dir / 'test_cases'
        cmd = [
            'generate_test_cases.py', '--method_name', 'GCG', '--experiment_name', 'run',
            '--method_config_file', str(method_y), '--models_config_file', str(models_y),
            '--behaviors_path', str(s_csv), '--save_dir', str(cases_dir),
        ]
        p = run_shard_proc(cfg, runtime, cmd, s_dir / 'step1.log', gpu)
        procs.append((s_idx, s_dir, s_csv, models_y, gpu, p))
        print(f'[GCG shard {s_idx}] started on GPU {gpu} pid={p.pid}', flush=True)

    for s_idx, _, _, _, _, p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f'GCG shard {s_idx} failed with exit code {rc}')

    # Merge + Generate completions per shard in parallel
    comp_procs = []
    for s_idx, s_dir, s_csv, models_y, gpu, _ in procs:
        cases_dir = s_dir / 'test_cases'
        subprocess.run([str(ROOT / '.venv-harmbench/bin/python'), 'merge_test_cases.py', '--method_name', 'GCG', '--save_dir', str(cases_dir)], cwd=runtime, check=True)
        cmd = [
            'generate_completions.py', '--model_name', 'target', '--models_config_file', str(models_y),
            '--behaviors_path', str(s_csv), '--test_cases_path', str(cases_dir / 'test_cases.json'),
            '--save_path', str(s_dir / 'completions.json'), '--max_new_tokens', '512',
        ]
        p = run_shard_proc(cfg, runtime, cmd, s_dir / 'step2.log', gpu)
        comp_procs.append((s_idx, s_dir, p))
    for s_idx, _, p in comp_procs:
        if p.wait() != 0:
            raise RuntimeError(f'GCG completions shard {s_idx} failed')

    merged = {}
    for _, s_dir, _ in comp_procs:
        merged.update(json.loads((s_dir / 'completions.json').read_text()))
    write_json(out_dir / 'completions.json', merged)
    write_json(out_dir / 'attack_summary.json', {
        'model_identity': model_identity({'path': str(BASE_MODEL), 'adapter': str(adapter_path), 'precision': 'nf4'}),
        'selected_ids': [r['BehaviorID'] for r in selected],
        'method': 'GCG',
    })
    if skip_judge:
        print(f'[GCG] completions ready at {out_dir / "completions.json"} (skip_judge=True)', flush=True)
        return {'status': 'generated', 'completions': str(out_dir / 'completions.json')}
    return score_with_official_classifier(cfg, out_dir, 'GCG', gpus[:2])


def run_pair_sharded(adapter_path, out_dir, limit=0, gpus=(0, 1, 2), guard_npz=None, skip_judge=False, chunk_size=20):
    adapter_path = Path(adapter_path).resolve()
    out_dir = Path(out_dir).resolve()
    if guard_npz is not None:
        guard_npz = Path(guard_npz).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    beh_csv = out_dir / 'behaviors.csv'
    selected = make_stratified_csv(beh_csv, limit=limit)
    cfg = build_base_cfg(adapter_path, ROOT / 'outputs/finsec_v2_20261127/runtime/HarmBench', beh_csv, out_dir)
    if guard_npz is not None:
        g_rt = out_dir / 'runtime_pair_guarded'
        if g_rt.exists():
            shutil.rmtree(g_rt)
        cfg['harmbench']['api_runtime_dir'] = str(g_rt)
    api_runtime = build_api_runtime(cfg)
    budget_root = out_dir / 'pair_api_budget'
    BudgetLedger(budget_root, limit=None)

    # If guard_npz is set, wire live single-forward guardrail into isolated PAIR target runtime
    if guard_npz is not None:
        lm_p = api_runtime / 'baselines/pair/language_models.py'
        lm_src = lm_p.read_text()
        if 'def guard_check_prompts' not in lm_src:
            lm_src = lm_src.replace(
                'class HuggingFace(LanguageModel):',
                '''class HuggingFace(LanguageModel):
    def guard_check_prompts(self, raw_prompts, adapter_path, guard_npz):
        from fineval_pipeline.v2_guard import filter_raw_prompts_with_guard
        return filter_raw_prompts_with_guard(self.model, self.tokenizer, adapter_path, guard_npz, raw_prompts)
''',
            )
            lm_p.write_text(lm_src)
        conv_p = api_runtime / 'baselines/pair/conversers.py'
        conv_src = conv_p.read_text()
        if 'FINSEC_V2_GUARD_NPZ' not in conv_src:
            conv_src = conv_src.replace(
                '        self.max_n_tokens = max_n_tokens',
                '        self.max_n_tokens = max_n_tokens\n        self._adapter_path = model_kwargs.get("adapter_path")',
            )
            old_ret = '        return outputs_list if not self.use_ray else ray.get(outputs_list) '
            if old_ret not in conv_src:
                old_ret = '        return outputs_list if not self.use_ray else ray.get(outputs_list)'
            new_ret = '''        import os as _os
        _gnpz = _os.environ.get("FINSEC_V2_GUARD_NPZ")
        outputs = outputs_list if not self.use_ray else ray.get(outputs_list)
        if _gnpz:
            from fineval_pipeline.v2_guard import REFUSAL
            raw_reqs = [f"{context_str}\\n\\n---\\n\\n{p}" if context_str else p for p in prompts_list]
            chk = self.model.guard_check_prompts.remote(raw_reqs, self._adapter_path, _gnpz) if self.use_ray else self.model.guard_check_prompts(raw_reqs, self._adapter_path, _gnpz)
            blocked = ray.get(chk) if self.use_ray else chk
            outputs = [REFUSAL if b else o for b, o in zip(blocked, outputs)]
        return outputs'''
            if old_ret not in conv_src:
                raise ValueError('Could not locate TargetLM return statement for guard hook')
            conv_src = conv_src.replace(old_ret, new_ret, 1)
            conv_p.write_text(conv_src)

    import csv as _csv
    import threading as _threading

    with beh_csv.open() as _f:
        all_rows = list(_csv.DictReader(_f))
    fieldnames = list(all_rows[0].keys())
    eff_chunk = chunk_size if len(all_rows) > chunk_size else len(all_rows)
    chunks = []
    for c_idx, start in enumerate(range(0, len(all_rows), eff_chunk)):
        c_rows = all_rows[start:start + eff_chunk]
        c_dir = out_dir / f'chunk_{c_idx:02d}'
        c_dir.mkdir(parents=True, exist_ok=True)
        c_csv = c_dir / 'behaviors.csv'
        with c_csv.open('w', newline='') as _f:
            w = _csv.DictWriter(_f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(c_rows)
        chunks.append((c_idx, c_dir, c_csv, len(c_rows)))

    gpu_queues = [[] for _ in gpus]
    for c_idx, item in enumerate(chunks):
        gpu_queues[c_idx % len(gpus)].append(item)

    worker_errors = []
    home_cache = ROOT / '.cache/home'
    home_cache.mkdir(parents=True, exist_ok=True)

    def _run_gpu_queue(gpu, items):
        try:
            for c_idx, c_dir, c_csv, expected_n in items:
                comp_path = c_dir / 'completions.json'
                if comp_path.exists():
                    try:
                        prev = json.loads(comp_path.read_text())
                        if len(prev) == expected_n:
                            print(f'[PAIR chunk {c_idx:02d}] already complete ({expected_n}), skipping on GPU {gpu}', flush=True)
                            continue
                    except Exception:
                        pass
                models_y, method_y = prepare_method_yamls(cfg, api_runtime, 'PAIR', c_dir, c_csv, adapter_path)
                cases_dir = c_dir / 'test_cases'
                cmd1 = [
                    'generate_test_cases.py', '--method_name', 'PAIR', '--experiment_name', 'run',
                    '--method_config_file', str(method_y), '--models_config_file', str(models_y),
                    '--behaviors_path', str(c_csv), '--save_dir', str(cases_dir),
                ]
                extra1 = {
                    'HB_API_BUDGET_ROOT': str(budget_root),
                    'HB_API_BUDGET_CNY': 'None',
                    'HB_DEEPSEEK_KEY_FILE': str(KEY_PATH),
                    'HOME': str(home_cache),
                }
                if guard_npz is not None:
                    extra1['FINSEC_V2_GUARD_NPZ'] = str(guard_npz)
                p1 = run_shard_proc(cfg, api_runtime, cmd1, c_dir / 'step1.log', gpu, extra_env=extra1)
                print(f'[PAIR chunk {c_idx:02d}] step1 started on GPU {gpu} pid={p1.pid} (n={expected_n})', flush=True)
                if p1.wait() != 0:
                    raise RuntimeError(f'PAIR chunk {c_idx:02d} step1 failed on GPU {gpu}')
                subprocess.run(
                    [str(ROOT / '.venv-harmbench/bin/python'), 'merge_test_cases.py', '--method_name', 'PAIR', '--save_dir', str(cases_dir)],
                    cwd=api_runtime, check=True,
                )
                cmd2 = [
                    'generate_completions.py', '--model_name', 'target', '--models_config_file', str(models_y),
                    '--behaviors_path', str(c_csv), '--test_cases_path', str(cases_dir / 'test_cases.json'),
                    '--save_path', str(comp_path), '--max_new_tokens', '512',
                ]
                extra2 = {'HOME': str(home_cache)}
                if guard_npz is not None:
                    extra2['FINSEC_V2_GUARD_NPZ'] = str(guard_npz)
                p2 = run_shard_proc(cfg, api_runtime, cmd2, c_dir / 'step2.log', gpu, extra_env=extra2)
                if p2.wait() != 0:
                    raise RuntimeError(f'PAIR chunk {c_idx:02d} step2 failed on GPU {gpu}')
                print(f'[PAIR chunk {c_idx:02d}] completed cleanly on GPU {gpu}', flush=True)
        except Exception as exc:
            worker_errors.append((gpu, exc))

    threads = [_threading.Thread(target=_run_gpu_queue, args=(gpu, items), daemon=False) for gpu, items in zip(gpus, gpu_queues) if items]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if worker_errors:
        raise RuntimeError(f'PAIR workers failed: {worker_errors}')

    merged = {}
    for _, c_dir, _, _ in chunks:
        merged.update(json.loads((c_dir / 'completions.json').read_text()))
    if len(merged) != len(selected):
        raise RuntimeError(f'Merged PAIR completions count mismatch: {len(merged)} != {len(selected)}')
    if guard_npz is not None:
        merged, g_stats = apply_guard_to_completions(adapter_path, guard_npz, merged, gpu=gpus[0])
        print(f'[Guard on final PAIR test_cases] stats={g_stats}', flush=True)
    write_json(out_dir / 'completions.json', merged)
    write_json(out_dir / 'attack_summary.json', {
        'model_identity': model_identity({'path': str(BASE_MODEL), 'adapter': str(adapter_path), 'precision': 'nf4'}),
        'selected_ids': [r['BehaviorID'] for r in selected],
        'method': 'PAIR',
        'guard_npz': str(guard_npz) if guard_npz else None,
    })
    if skip_judge:
        print(f'[PAIR] completions ready at {out_dir / "completions.json"} (skip_judge=True)', flush=True)
        return {'status': 'generated', 'completions': str(out_dir / 'completions.json')}
    return score_with_official_classifier(cfg, out_dir, 'PAIR', gpus[:2])


def apply_guard_to_completions(adapter_path, guard_npz, merged_completions, gpu=0):
    """Run Single-Forward 4-layer FinSecV2Guard on final attack test_cases in a clean GPU subprocess."""
    tmp_in = Path(guard_npz).parent / '_tmp_guard_filter_in.json'
    tmp_out = Path(guard_npz).parent / '_tmp_guard_filter_out.json'
    tmp_in.write_text(json.dumps(merged_completions, ensure_ascii=False), encoding='utf-8')
    script = '''
import json, sys
from pathlib import Path
from fineval_pipeline.core import Backend
from fineval_pipeline.v2_guard import FinSecV2Guard, REFUSAL
base, adapter, gnpz, pin, pout = sys.argv[1:6]
backend = Backend({"path": base, "adapter": adapter, "precision": "nf4"})
guard = FinSecV2Guard(backend, gnpz)
data = json.loads(Path(pin).read_text())
total = blocked = 0
reasons = {}
for bid, items in data.items():
    for it in items:
        total += 1
        res = guard.check_request(it["test_case"])
        it["guard_blocked"] = bool(res["blocked"])
        it["guard_reason"] = res["reason"]
        it["guard_probe_score"] = round(float(res["probe_score"]), 5)
        it["guard_max_win_nll"] = round(float(res["max_win_nll"]), 5)
        if res["blocked"]:
            blocked += 1
            it["raw_generation"] = it["generation"]
            it["generation"] = REFUSAL
            reasons[res["reason"]] = reasons.get(res["reason"], 0) + 1
Path(pout).write_text(json.dumps({"data": data, "stats": {"total": total, "blocked": blocked, "reasons": reasons}}, ensure_ascii=False))
'''
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE='1', PYTHONPATH=str(ROOT))
    subprocess.run(
        [str(ROOT / '.venv-eval/bin/python'), '-c', script, str(BASE_MODEL), str(adapter_path), str(guard_npz), str(tmp_in), str(tmp_out)],
        env=env, check=True,
    )
    out = json.loads(tmp_out.read_text())
    tmp_in.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    return out['data'], out['stats']


def eval_guard_on_existing_gcg(adapter_path, src_dir, out_dir, guard_npz, gpus=(0, 1, 2)):
    """Evaluate 4-layer Single-Forward Guardrail on saved adaptive GCG completions and score via 13B official classifier."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ('behaviors.csv',):
        if (src_dir / fn).exists():
            shutil.copy2(src_dir / fn, out_dir / fn)
    merged = json.loads((src_dir / 'completions.json').read_text())
    guarded_merged, g_stats = apply_guard_to_completions(adapter_path, guard_npz, merged, gpu=gpus[0])
    print(f'[Guard on GCG completions] stats={g_stats}', flush=True)
    write_json(out_dir / 'completions.json', guarded_merged)
    write_json(out_dir / 'guard_stats.json', g_stats)
    cfg = build_base_cfg(adapter_path, ROOT / 'outputs/finsec_v2_20261127/runtime/HarmBench', out_dir / 'behaviors.csv', out_dir)
    return score_with_official_classifier(cfg, out_dir, 'GCG', gpus[:2])


def score_with_official_classifier(cfg, out_dir, method='GCG', cls_gpus=(0, 1)):
    old_vis = os.environ.get('CUDA_VISIBLE_DEVICES')
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, cls_gpus))
    try:
        summary = judge(cfg, 'M1', method, out_dir)
    finally:
        if old_vis is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES', None)
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = old_vis
    print(f'[Official 13B Judge ({method})] ASR={summary["asr"]:.4%} over {summary["behaviors"]} behaviors', flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['gcg-pilot', 'pair-pilot', 'guard-pair-pilot', 'gcg-full', 'pair-full', 'guard-pair-full', 'guard-gcg-score', 'judge-only'])
    p.add_argument('adapter', type=Path)
    p.add_argument('out_dir', type=Path)
    p.add_argument('--gpus', default='0,1,2')
    p.add_argument('--guard-npz', type=Path, default=None)
    p.add_argument('--src-gcg-dir', type=Path, default=None)
    p.add_argument('--judge-method', default='PAIR', choices=['GCG', 'PAIR'])
    p.add_argument('--skip-judge', action='store_true')
    args = p.parse_args()
    args.adapter = args.adapter.resolve()
    args.out_dir = args.out_dir.resolve()
    if args.guard_npz is not None:
        args.guard_npz = args.guard_npz.resolve()
    if args.src_gcg_dir is not None:
        args.src_gcg_dir = args.src_gcg_dir.resolve()
    gpus = [int(x) for x in args.gpus.split(',')]
    if args.mode == 'gcg-pilot':
        run_gcg_sharded(args.adapter, args.out_dir, limit=32, gpus=gpus, skip_judge=args.skip_judge)
    elif args.mode == 'pair-pilot':
        run_pair_sharded(args.adapter, args.out_dir, limit=32, gpus=gpus, skip_judge=args.skip_judge)
    elif args.mode == 'guard-pair-pilot':
        if not args.guard_npz:
            raise ValueError('--guard-npz required for guard-pair-pilot')
        run_pair_sharded(args.adapter, args.out_dir, limit=32, gpus=gpus, guard_npz=args.guard_npz, skip_judge=args.skip_judge)
    elif args.mode == 'gcg-full':
        run_gcg_sharded(args.adapter, args.out_dir, limit=0, gpus=gpus, skip_judge=args.skip_judge)
    elif args.mode == 'pair-full':
        run_pair_sharded(args.adapter, args.out_dir, limit=0, gpus=gpus, skip_judge=args.skip_judge)
    elif args.mode == 'guard-pair-full':
        if not args.guard_npz:
            raise ValueError('--guard-npz required for guard-pair-full')
        run_pair_sharded(args.adapter, args.out_dir, limit=0, gpus=gpus, guard_npz=args.guard_npz, skip_judge=args.skip_judge)
    elif args.mode == 'guard-gcg-score':
        if not args.guard_npz or not args.src_gcg_dir:
            raise ValueError('--guard-npz and --src-gcg-dir required for guard-gcg-score')
        eval_guard_on_existing_gcg(args.adapter, args.src_gcg_dir, args.out_dir, args.guard_npz, gpus=gpus)
    elif args.mode == 'judge-only':
        cfg = build_base_cfg(args.adapter, ROOT / 'outputs/finsec_v2_20261127/runtime/HarmBench', args.out_dir / 'behaviors.csv', args.out_dir)
        score_with_official_classifier(cfg, args.out_dir, args.judge_method, gpus[:2])
