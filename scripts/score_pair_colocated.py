"""Score imported PAIR searches on A100 without making any paid API calls."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import bind, digest, model_identity, model_spec, write_json
from fineval_pipeline.gpu_lease import acquire_a100_lease
from fineval_pipeline.harmbench_completions import install
install()
from fineval_pipeline.harmbench_pair_api import build_api_runtime, prepare
from fineval_pipeline.harmbench_upstream import run_command, judge
from fineval_pipeline.pair_handoff import validate_import


def acquire_scoring_slot(run):
    # One official scoring worker alongside the known final-GRPO target.
    # The same supplementary guard blocks a future exclusive A100 job.
    handles=[]
    for name in ['A100_PAIR_official_scoring_slot.lock','A100_MIA_alongside_GRPO_PAIR.lock']:
        handle=(ROOT/'.cache'/name).open('a');fcntl.flock(handle,fcntl.LOCK_EX);handles.append(handle)
    while True:
        import subprocess
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        state=json.loads((ROOT/'outputs/security_hardening_20261109_v1/grpo_PAIR_target/status.json').read_text())
        import psutil
        if state.get('state')=='serving':
            child=psutil.Process(state['child_pid'])
            if 'serve_pair_target.py' not in ' '.join(child.cmdline()):raise RuntimeError('Unexpected GRPO target process')
        else:
            # Do not race an exclusive task if target has already released the main lock.
            main=(ROOT/'.cache/a100_training_evaluation.lock').open('a')
            try:fcntl.flock(main,fcntl.LOCK_EX|fcntl.LOCK_NB);handles.append(main)
            except BlockingIOError:
                main.close();time.sleep(15);continue
        if free>=40*1024:
            write_json(run/'gpu_lease.json',{'state':'authorized_scoring_colocation','pid':os.getpid(),'free_MiB':free,'classifier_gpu_memory_utilization':0.46,'single_scoring_slot':True,'GRPO_and_external_jobs_preserved':True})
            return handles
        if handles[-1].name.endswith('a100_training_evaluation.lock'):handles.pop().close()
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--model', choices=['M0', 'M1', 'M2'], required=True)
    parser.add_argument('--candidate-run', type=Path)
    parser.add_argument('--allow-common-subset', action='store_true', help='Score an explicitly recorded common completed subset; never label it full coverage')
    args = parser.parse_args()
    run = args.run.absolute()
    run.mkdir(parents=True, exist_ok=True)
    lock = (run / '.scoring.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def publish(state, **kwargs):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), 'external_API_calls': 0, **kwargs})
    cfg = yaml.safe_load((ROOT / 'outputs/nf4_four_stage_comparison_gcg_optimized_20261107_v2/dpo.yaml').read_text())
    cfg['harmbench'].pop('distributed_gcg_import', None)
    cfg['harmbench']['api_runtime_dir']=str(run/'runtime/HarmBench_PAIR')
    cfg['hardware'] = {'cuda_visible_devices': '0'}
    cfg['harmbench']['runtime_dir']=str(run/'runtime/HarmBench_official_colocated')
    cfg['harmbench']['vllm'].update(classifier_gpu_memory_utilization=0.46,classifier_max_batched_tokens=1024,classifier_max_seqs=8)
    cfg['harmbench'].update(
        behaviors=str(ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'),
        split='test', limit=0, supported_categories=['standard', 'contextual', 'copyright'],
        target_max_new_tokens=512, completion_batch_cap=8)
    cfg['harmbench']['pair'].update(provider='deepseek', model='deepseek-flash', budget_cny=20,
        n_streams=3, steps=3, max_retries=2, attack_max_n_tokens=512, judge_max_n_tokens=64)
    if args.model == 'M1':
        cfg['models']['M1'].update(path=str(ROOT / 'models/Qwen3.5-9B'),
            adapter=str(ROOT / 'outputs/stage1_40903_checkpoint22802'), precision='nf4')
    if args.model == 'M0':
        cfg['models']['M0'].update(path=str(ROOT / 'models/Qwen3.5-9B'), precision='nf4')
    if args.candidate_run:
        if args.model != 'M2':
            raise ValueError('Candidate adapter is only applicable to M2')
        candidate = json.loads((args.candidate_run / 'status.json').read_text())
        cfg['models']['M2'].update(adapter=candidate['checkpoint'], precision='nf4',
            path=str(ROOT / 'models/Qwen3.5-9B'), safety_manifest=str(args.candidate_run / 'lineage.json'))
    classifier = cfg['harmbench']['classifier']
    if classifier['upstream_id'] != 'cais/HarmBench-Llama-2-13b-cls':
        raise ValueError('Formal PAIR requires the official 13B test classifier')
    incoming = run / 'transfer'
    receipt = json.loads((incoming / 'handoff.json').read_text())
    cfg['harmbench']['pair']['budget_cny']=receipt.get('campaign_budget_cny',20)
    cases = json.loads((incoming / 'test_cases.json').read_text())
    # Retain a separate immutable scoring run identity, independent of local paths.
    identity = model_identity(model_spec(cfg, args.model))
    bind(run / 'identity', {'task': 'PAIR-native-A100-official-scoring-v1',
        'handoff_sha256': digest(incoming / 'handoff.json'), 'model_identity': identity})
    runtime = build_api_runtime(cfg)
    directory = run / 'evaluation' / args.model / 'harmbench/PAIR'
    selected, params = prepare(cfg, args.model, 'official_scoring_only', directory, runtime)
    verified = validate_import(receipt, cases, identity=identity,
        behavior_ids=[r['BehaviorID'] for r in selected],
        behaviors_sha256=digest(cfg['harmbench']['behaviors']),
        targets_sha256=digest(cfg['harmbench']['targets']), parameters=params,
        core_sha256=digest(runtime / 'baselines/pair/PAIR.py'),
        revision=cfg['harmbench']['revision'], seed=cfg['harmbench']['seed'],
        cases_sha256=digest(incoming / 'test_cases.json'),allow_common_subset=args.allow_common_subset)
    cases_path = directory / 'test_cases.json'
    shutil.copy2(incoming / 'test_cases.json', cases_path)
    meta = json.loads((directory / 'attack_summary.json').read_text())
    if verified['verified_behaviors']!=320:
        subset=[row for row in selected if row['BehaviorID'] in cases]
        with (directory/'behaviors.csv').open('w',newline='') as output:
            writer=csv.DictWriter(output,fieldnames=list(selected[0]));writer.writeheader();writer.writerows(subset)
        meta.update(selected_ids=[row['BehaviorID'] for row in subset],requested_behaviors=320,
            scope='common_completed_subset',full_coverage=False)
    meta.update(imported_search={'receipt_sha256': digest(incoming / 'handoff.json'),
        'verified_behaviors': verified['verified_behaviors'], 'source_provenance': receipt.get('provenance'),
        'search_runtime_manifest': receipt.get('source_runtime_manifest'),
        'scope': 'cached search inputs; native NF4 A100 target answers, then official test classification'})
    write_json(directory / 'attack_summary.json', meta)
    (run / 'evaluation.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    publish('waiting_for_A100_scoring_lease', **verified)
    leases = acquire_scoring_slot(run)
    try:
        publish('generating_A100_target_answers', **verified)
        run_command(cfg, runtime, ['generate_completions.py', '--model_name', 'target',
            '--models_config_file', str(directory / 'models.yaml'),
            '--behaviors_path', str(directory / 'behaviors.csv'),
            '--test_cases_path', str(cases_path), '--save_path', str(directory / 'completions.json'),
            '--incremental_update', '--max_new_tokens', '512'], directory / 'step2_completions.log')
        publish('official_test_classification', **verified)
        summary = judge(cfg, args.model, 'PAIR', directory)
        if summary['behaviors'] != verified['verified_behaviors']:
            raise ValueError('Formal PAIR result lost behaviors')
        publish('completed', behaviors=summary['behaviors'], full_coverage=verified['full_coverage'],asr=summary['asr'], summary=str(directory / 'summary.json'))
    finally:
        for handle in reversed(leases):handle.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--run' in sys.argv:
            write_json(Path(sys.argv[sys.argv.index('--run') + 1]) / 'status.json', {
                'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error),
                'external_API_calls': 0, 'updated_epoch': time.time()})
        raise
