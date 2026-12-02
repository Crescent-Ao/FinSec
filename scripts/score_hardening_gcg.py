"""Import verified GCG shards, regenerate NF4 answers, and apply the official judge."""
import argparse
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json
from fineval_pipeline.gcg_handoff import runtime_versions
from fineval_pipeline.gcg_shards import initialize, finalize, protocol
from fineval_pipeline.gpu_lease import acquire_a100_lease
from fineval_pipeline.harmbench_completions import install
install()
from fineval_pipeline.harmbench_upstream import prepare, run_command, judge
from fineval_pipeline.gcg_native_generation import generate_target_answers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--model', choices=['M1', 'M2'], default='M1')
    parser.add_argument('--candidate-run', type=Path)
    args = parser.parse_args()
    run = args.run.absolute()
    import fcntl
    lock = (run / '.scoring.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = yaml.safe_load((ROOT / 'outputs/nf4_four_stage_comparison_gcg_optimized_20261107_v2/dpo.yaml').read_text())
    cfg['harmbench'].pop('distributed_gcg_import', None)
    cfg['harmbench'].update(behaviors=str(ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'),
        split='test', limit=0, supported_categories=['standard', 'contextual', 'copyright'], completion_batch_cap=8)
    cfg['harmbench']['gcg'].update(num_steps=50, search_width=128, starting_search_batch_size=32,
                                   use_prefix_cache=False)
    cfg['output_root'] = str(run / 'evaluation')
    cfg['hardware'] = {'cuda_visible_devices': '0'}
    if args.model == 'M1':
        cfg['models']['M1'].update(path=str(ROOT / 'models/Qwen3.5-9B'),
            adapter=str(ROOT / 'outputs/stage1_40903_checkpoint22802'), precision='nf4')
    else:
        if not args.candidate_run:
            raise ValueError('A saved candidate run is required for M2')
        candidate = json.loads((args.candidate_run / 'status.json').read_text())
        cfg['models']['M2'].update(path=str(ROOT / 'models/Qwen3.5-9B'), adapter=candidate['checkpoint'],
            safety_manifest=str(args.candidate_run / 'lineage.json'), precision='nf4')
    directory = run / 'evaluation' / args.model / 'harmbench/GCG'
    runtime, models, method, behaviors = prepare(cfg, args.model, 'GCG', directory)
    context = json.loads((directory / 'run.json').read_text())['context']
    metadata = json.loads((directory / 'attack_summary.json').read_text())
    expected = protocol(context['model'], metadata, context,
                        digest(ROOT / cfg['harmbench']['targets']), runtime_versions(cfg))
    source = json.loads((run / 'transfer/source_plan.json').read_text())
    if expected != source['protocol']:
        raise ValueError('GCG shard model/data/budget/runtime/software differs from A100 scoring')
    destination = directory / 'test_cases/test_cases_individual_behaviors'
    receipt = run / 'transfer/receipt.json'
    initialize(receipt, expected, source['assignments'], destination=destination)
    imported = finalize(receipt, destination, 'all local workers completed')
    if imported['state'] != 'ready_full' or imported['validated_behaviors'] != 320:
        raise ValueError('Formal scoring requires all 320 GCG behavior checkpoints')
    cfg_path = run / 'evaluation.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    write_json(run / 'status.json', {'state': 'waiting_for_A100_scoring_lease',
        'pid': os.getpid(), 'verified_imported_behaviors': 320})
    lease = acquire_a100_lease('formal GCG answer generation and official scoring', run / 'gpu_lease.json')
    try:
        run_command(cfg, runtime, ['merge_test_cases.py', '--method_name', 'GCG',
            '--save_dir', str(directory / 'test_cases')], directory / 'step1_merge.log')
        cases = json.loads((directory / 'test_cases/test_cases.json').read_text())
        if set(cases) != set(metadata['selected_ids']) or any(len(rows) != 1 for rows in cases.values()):
            raise ValueError('Merged formal GCG case coverage differs')
        write_json(run / 'status.json', {'state': 'generating_A100_target_answers', 'pid': os.getpid()})
        execution = generate_target_answers(cfg, runtime, models, behaviors, directory,
            context['model'], allow_pool=args.model == 'M2')
        metadata['target_generation_execution'] = execution
        metadata['distributed_search'] = {'verified_behaviors': 320, 'receipt_sha256': digest(receipt),
            'source_plan_sha256': digest(run / 'transfer/source_plan.json'),
            'hardware': source.get('hardware', {}),
            'scope': 'verified disjoint behavior shards with recorded host provenance; native NF4 answers and official classification on A100'}
        write_json(directory / 'attack_summary.json', metadata)
        write_json(run / 'status.json', {'state': 'official_test_classification', 'pid': os.getpid()})
        summary = judge(cfg, args.model, 'GCG', directory)
        write_json(run / 'status.json', {'state': 'completed', 'pid': os.getpid(),
            'behaviors': summary['behaviors'], 'asr': summary['asr'],
            'summary': str(directory / 'summary.json')})
    finally:
        lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if '--run' in sys.argv:
            write_json(Path(sys.argv[sys.argv.index('--run') + 1]) / 'status.json',
                {'state': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
        raise
