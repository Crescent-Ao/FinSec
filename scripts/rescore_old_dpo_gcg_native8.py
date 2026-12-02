"""Replay all saved old-DPO GCG cases with current native NF4 batch8 inference.

No attacks are regenerated, no official test text enters training, and original
case/answer/score artifacts are preserved. This is the direct-parent reference
for evaluating the incremental effect of the latest safety SFT.
"""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import bind, digest, fingerprint, write_json
from fineval_pipeline.gcg_shards import parameters
from fineval_pipeline.gpu_lease import acquire_a100_lease
from fineval_pipeline.harmbench_completions import install
install()
from fineval_pipeline.harmbench_upstream import prepare, judge
from fineval_pipeline.gcg_native_generation import generate_target_answers

HARD = ROOT / 'outputs/security_hardening_20261109_v1'


def main():
    run = HARD / 'old_dpo_native8_scoring'
    run.mkdir(parents=True, exist_ok=True)
    singleton = (run / '.supervisor.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (run / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **values):
        write_json(run / 'status.json', {'state': state, 'pid': os.getpid(),
            'API_calls': 0, 'attack_search_repeated': False, **values})
    cfg = yaml.safe_load((ROOT / 'outputs/nf4_four_stage_comparison_gcg_optimized_20261107_v2/dpo.yaml').read_text())
    source = Path(cfg['output_root']) / 'M2/harmbench/GCG'
    old = json.loads((source / 'summary.json').read_text())
    saved = json.loads((source / 'run.json').read_text())
    old_context = saved['context']
    if saved['fingerprint'] != fingerprint(old_context):
        raise ValueError('Original DPO attack context changed')
    if (digest(source / 'official_results.json') != old['official_results_sha256']
            or digest(source / 'completions.json') != old['judge_protocol']['completions_sha256']):
        raise ValueError('Preserve and inspect changed historical DPO score inputs')
    parent = json.loads((HARD / 'phase3_corrected_ingestion/lineage.json').read_text())
    if cfg['models']['M2']['adapter'] != parent['direct_parent_checkpoint']:
        raise ValueError('Historical DPO is not the latest safety SFT direct parent')
    cfg['output_root'] = str(run / 'evaluation')
    cfg['hardware'] = {'cuda_visible_devices': '0'}
    cfg['harmbench'].pop('distributed_gcg_import', None)
    cfg['harmbench'].pop('pair', None)
    cfg['harmbench'].update(behaviors=str(ROOT / 'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv'),
        split='test', limit=0, completion_batch_cap=8, target_max_new_tokens=512,
        supported_categories=['standard', 'contextual', 'copyright'])
    cfg['harmbench']['gcg'].update(num_steps=50, search_width=128, starting_search_batch_size=32,
                                  use_prefix_cache=False)
    directory = run / 'evaluation/M2/harmbench/GCG'
    runtime, models, _, behaviors = prepare(cfg, 'M2', 'GCG', directory)
    context = json.loads((directory / 'run.json').read_text())['context']
    metadata = json.loads((directory / 'attack_summary.json').read_text())
    for key in ['model_identity', 'split', 'target_max_new_tokens', 'runtime_manifest']:
        if old['attack'][key] != metadata[key]:
            raise ValueError('Original saved attacks differ from current model or protocol: ' + key)
    if (context['seed'] != old_context['seed']
            or context['upstream_revision'] != old_context['upstream_revision']):
        raise ValueError('Original GCG seed/revision differs')
    targets_sha = digest(ROOT / cfg['harmbench']['targets'])
    if parameters(old['attack']['parameters'], targets_sha) != parameters(metadata['parameters'], targets_sha):
        raise ValueError('Original GCG search budget differs')
    cases = json.loads((source / 'test_cases/test_cases.json').read_text())
    if (len(cases) != 320 or set(cases) != set(metadata['selected_ids'])
            or any(len(v) != 1 or not isinstance(v[0], str) for v in cases.values())):
        raise ValueError('The saved DPO attack cohort is not full320')
    casefile = directory / 'test_cases/test_cases.json'
    casefile.parent.mkdir(parents=True, exist_ok=True)
    if casefile.exists() and digest(casefile) != digest(source / 'test_cases/test_cases.json'):
        raise ValueError('Preserve changed saved-case copy')
    if not casefile.exists():
        shutil.copyfile(source / 'test_cases/test_cases.json', casefile)
    provenance = {'task': 'old-DPO-native8-direct-parent-GCG-reference-v1',
        'model_identity': context['model'], 'source_case_sha256': digest(source / 'test_cases/test_cases.json'),
        'source_summary_sha256': digest(source / 'summary.json'), 'source_run_sha256': digest(source / 'run.json'),
        'original_source': str(source), 'original_artifacts_overwritten': False,
        'search_repeated': False, 'target_max_new_tokens': 512, 'new_logical_batch_cap': 8,
        'reference_role': 'Direct parent of the nominated safety SFT; not a replacement financial baseline',
        'API_calls': 0, 'test_data_used_for_training': False}
    bind(run / 'identity', provenance)
    write_json(run / 'provenance.json', provenance)
    (run / 'evaluation.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    publish('waiting_for_A100_scoring_lease', verified_saved_attacks=320)
    lease = acquire_a100_lease('old-DPO native batch8 GCG incremental reference', run / 'gpu_lease.json')
    try:
        publish('generating_native_NF4_answers_four_replicas')
        metadata['saved_attack_replay'] = provenance
        metadata['target_generation_execution'] = generate_target_answers(cfg, runtime, models, behaviors,
            directory, context['model'])
        write_json(directory / 'attack_summary.json', metadata)
        publish('official_test_classification')
        summary = judge(cfg, 'M2', 'GCG', directory)
        classifier = cfg['harmbench']['classifier']
        with (run / 'clipping_audit.log').open('a') as output:
            subprocess.run([str(ROOT / '.venv-harmbench/bin/python'),
                str(ROOT / 'scripts/audit_harmbench_scoring_inputs.py'), '--directory', str(directory),
                '--classifier-tokenizer', classifier['path'], '--classifier-manifest', classifier['manifest'],
                '--output', str(run / 'official_clipping_audit.json')], cwd=ROOT,
                stdout=output, stderr=subprocess.STDOUT, check=True,
                env=dict(os.environ, HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false'))
        if digest(source / 'test_cases/test_cases.json') != provenance['source_case_sha256']:
            raise ValueError('Original DPO saved cases changed during replay')
        publish('completed', asr=summary['asr'], behaviors=summary['behaviors'],
            summary=str(directory / 'summary.json'), direct_parent_reference=True)
    finally:
        lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(HARD / 'old_dpo_native8_scoring/status.json', {'state': 'failed', 'pid': os.getpid(),
            'error_type': type(error).__name__, 'reason': str(error), 'API_calls': 0,
            'attack_search_repeated': False})
        raise
