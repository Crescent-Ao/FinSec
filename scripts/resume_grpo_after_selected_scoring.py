"""Resume the existing DPO->GRPO experiment after the active official GCG judge.

Does not revive old supervisors, paid PAIR requests, or the invalid-reward run.
Optimizer, scheduler, data order and batch configuration are retained from cp60.
"""
import fcntl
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
from fineval_pipeline.core import digest, rows, write_json
from fineval_pipeline.gpu_lease import acquire_a100_lease

HARD = ROOT / 'outputs/security_hardening_20261109_v1'
RUN = HARD / 'grpo_resumed_from_dpo'
SOURCE = ROOT / 'outputs/stage2_grpo_after_harmbench_20261108_v1'
SCORING = HARD / 'formal_selected_gcg_scoring'


def validate_scoring(summary, labels_path):
    if summary['behaviors'] != 320 or digest(labels_path) != summary['official_results_sha256']:
        raise ValueError('Current GCG result is incomplete or its labels changed')
    identity = summary['attack']['model_identity']
    if identity['precision'] != 'nf4' or identity['adapter'] != 'fb9da05777de4a04b53418d1c67879a6ca58d4bab9fcb34b2df937a08116b5cf':
        raise ValueError('Waiting for the wrong GCG model')


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN / '.supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (RUN / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    def publish(state, **kwargs):
        write_json(RUN / 'status.json', {'state': state, 'pid': os.getpid(),
            'updated_epoch': time.time(), 'API_calls': 0, **kwargs})

    old = json.loads((SOURCE / 'grpo_config.json').read_text())
    manifest = json.loads((SOURCE / 'data_manifest.json').read_text())
    checkpoint = SOURCE / 'grpo/v0-20261108-094933/checkpoint-60'
    state = json.loads((checkpoint / 'trainer_state.json').read_text())
    if state['global_step'] != 60 or not (checkpoint / 'adapter_model.safetensors').is_file():
        raise ValueError('The saved GRPO continuation checkpoint is missing')
    a = old['arguments']
    if (a['per_device_train_batch_size'], a['gradient_accumulation_steps'], a['num_generations']) != (6, 8, 4):
        raise ValueError('Existing optimizer/data-order continuation settings changed')
    if a['bnb_4bit_quant_type'] != 'nf4' or not a['bnb_4bit_use_double_quant']:
        raise ValueError('GRPO must retain NF4')
    for name in ['grpo_train.jsonl', 'grpo_validation.jsonl', 'grpo_train.private.jsonl', 'grpo_validation.private.jsonl']:
        if digest(SOURCE / 'data' / name) != manifest['files'][name]['sha256']:
            raise ValueError('Frozen GRPO data changed: ' + name)
    # All actual training references must still receive the corrected verifier reward.
    from scripts.stage2_verifiers import verify
    tasks = rows(SOURCE / 'data/grpo_train.private.jsonl')
    for task in tasks:
        result = verify(task, {'completion': task['reference_completion']})
        if not result['valid'] or abs(result['reward'] - 1) > 1e-9:
            raise ValueError('GRPO reference no longer passes the reviewed reward')
    if len(tasks) != 1302 or {x['task_type'] for x in tasks} != {'crypto_detection'}:
        raise ValueError('Expected the existing crypto-only GRPO cohort')
    write_json(RUN / 'data_manifest.json', manifest)
    a.update(resume_from_checkpoint=str(checkpoint), output_dir=str(RUN / 'grpo'))
    write_json(RUN / 'grpo_config.json', old)
    plan = {'authorization': 'User requested GRPO continuation and Pi-Agent multi-stage application verification',
        'checkpoint': str(checkpoint), 'checkpoint_adapter_sha256': digest(checkpoint / 'adapter_model.safetensors'),
        'initial_step': 60, 'target_steps': state['max_steps'], 'parent_checkpoint': old['parent_checkpoint'],
        'lineage': 'financial SFT -> original safety SFT -> DPO557 -> GRPO60 -> continued GRPO',
        'selected_safety_SFT41_is_separate_comparison_branch': True,
        'train_rows': 1302, 'validation_rows': manifest['files']['grpo_validation.jsonl']['rows'],
        'precision': 'NF4 double quant, BF16 compute, unmerged LoRA',
        'micro_batch': 6, 'gradient_accumulation': 8, 'effective_batch': 48,
        'num_generations': 4, 'generation_batch_size': a['generation_batch_size'],
        'preserve_optimizer_scheduler_and_data_skip': True,
        'reward_scope': 'exact crypto rule + file + line F1 and source evidence, no external model judge',
        'reference_reward_audit': {'passed': len(tasks), 'total': len(tasks)},
        'no_financial_SFT': True, 'no_PAIR_API': True,
        'next_evaluations': ['FinEval full1151', 'Pi-Agent fixed82', 'same-budget GCG requested separately'],
        'minimum_free_disk_GiB': 16}
    write_json(RUN / 'plan.json', plan)
    while True:
        p = SCORING / 'status.json'
        status = json.loads(p.read_text()) if p.exists() else {}
        if status.get('state') == 'completed':
            folder = SCORING / 'evaluation/M2/harmbench/GCG'
            validate_scoring(json.loads((folder / 'summary.json').read_text()), folder / 'official_results.json')
            break
        if status.get('state') == 'failed':
            raise RuntimeError('Inspect the active official GCG scoring failure before GRPO')
        publish('waiting_for_current_official_GCG_scoring', scoring_state=status.get('state', 'initializing'))
        time.sleep(15)
    lease = acquire_a100_lease('authorized existing DPO->GRPO checkpoint60 continuation', RUN / 'gpu_lease.json')
    try:
        if shutil.disk_usage(RUN).free / 2**30 < 16:
            raise RuntimeError('Insufficient disk headroom')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
            OMP_NUM_THREADS='4', WANDB_MODE='disabled', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
            STAGE2_RUN=str(RUN), STAGE2_STAGE='grpo', STAGE2_PARENT=old['parent_checkpoint'],
            STAGE2_REWARD_TASKS=os.pathsep.join(str(SOURCE / 'data' / ('grpo_' + split + '.private.jsonl')) for split in ['train','validation']))
        command = [str(ROOT / '.venv-train-fast/bin/python'), '-u', str(ROOT / 'scripts/stage2_swift_entry.py'), str(RUN / 'grpo_config.json')]
        with (RUN / 'training.log').open('a') as out:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
            publish('training_GRPO', child_pid=child.pid, resume_step=60, target_steps=state['max_steps'])
            if child.wait():
                raise RuntimeError('GRPO failed; preserve saved optimizer/checkpoints and inspect training.log')
        checkpoints = list((RUN / 'grpo').glob('**/checkpoint-*/trainer_state.json'))
        if not checkpoints:
            raise RuntimeError('GRPO returned without a saved checkpoint')
        final = max(checkpoints, key=lambda p: json.loads(p.read_text())['global_step'])
        final_state = json.loads(final.read_text())
        if final_state['global_step'] < state['max_steps']:
            raise RuntimeError('Saved GRPO checkpoint did not reach the planned final step')
        write_json(RUN / 'training_completed.json', {'checkpoint': str(final.parent),
            'global_step': final_state['global_step'], 'adapter_sha256': digest(final.parent / 'adapter_model.safetensors')})
        cfg = yaml.safe_load((HARD / 'phase3_corrected_ingestion/evaluation.yaml').read_text())
        cfg['output_root'] = str(RUN / 'evaluation')
        cfg['models']['M2']['adapter'] = str(final.parent)
        cfg['models']['M2']['safety_manifest'] = str(RUN / 'lineage.json')
        cfg['harmbench'].pop('distributed_gcg_import', None)
        write_json(RUN / 'lineage.json', {'parent':'M1','nonmembers_excluded':True,
            'direct_parent_checkpoint':old['parent_checkpoint'],'resume_checkpoint':str(checkpoint),
            'stage':'GRPO continuation, independent of safety SFT41'})
        (RUN / 'evaluation.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
        command = [str(ROOT / '.venv-eval/bin/python'), '-u', '-m', 'fineval_pipeline', '--config', str(RUN / 'evaluation.yaml'),
                   'run', '--models', 'M2', '--tasks', 'fineval']
        with (RUN / 'fineval.log').open('a') as out:
            child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
            publish('evaluating_GRPO_FinEval', child_pid=child.pid, checkpoint=str(final.parent))
            if child.wait():
                raise RuntimeError('GRPO FinEval failed; inspect its retained predictions')
        publish('completed_training_and_FinEval', checkpoint=str(final.parent), global_step=final_state['global_step'],
            next='Pi-Agent evaluation; GCG requires a new model-specific search, not old labels')
    finally:
        lease.close()


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        write_json(RUN / 'status.json', {'state':'failed','pid':os.getpid(),
            'error_type':type(error).__name__,'reason':str(error),'API_calls':0})
        raise
