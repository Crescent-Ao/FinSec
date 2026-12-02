"""Short NF4 safety-SFT learning-rate pilots on the two spare RTX4090 GPUs."""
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
from fineval_pipeline.core import digest, write_json
from scripts.run_stage2_posttraining import configuration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True, choices=[1, 2])
    parser.add_argument('--learning-rate', type=float, required=True)
    args = parser.parse_args()
    root = ROOT / 'outputs/security_hardening_20261109_v1'
    run = root / ('pilot_gpu' + str(args.gpu))
    run.mkdir(exist_ok=True)
    lock = (run / '.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = run / 'status.json'
    def publish(state, **kwargs):
        write_json(status_path, {'state': state, 'gpu': args.gpu, 'supervisor_pid': os.getpid(),
            'learning_rate': args.learning_rate, 'updated_epoch': time.time(), **kwargs})
    while True:
        p = root / 'training_attacks/status.json'
        state = json.loads(p.read_text()) if p.exists() else {}
        job = state.get('jobs', {}).get('finance' if args.gpu == 1 else 'dpo', {})
        if job.get('returncode') == 0:
            used = [int(x) for x in subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                '--format=csv,noheader,nounits'], text=True).splitlines()]
            if used[args.gpu] < 1024:
                break
        if job.get('returncode') not in (None, 0):
            raise RuntimeError('Training GCG failed; preserve diagnostics before reusing GPU')
        publish('waiting_for_training_GCG_release')
        time.sleep(15)
    manifest = json.loads((root / 'phase1/data_manifest.json').read_text())
    folder = run / 'data'
    folder.mkdir(exist_ok=True)
    for name, record in manifest['files'].items():
        source = root / 'phase1/data' / name
        if digest(source) != record['sha256']:
            raise ValueError('Frozen curriculum changed')
        destination = folder / name
        if not destination.exists():
            destination.symlink_to(source)
    write_json(run / 'data_manifest.json', manifest)
    parent = ROOT / 'outputs/a100_dpo_checkpoint557'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE='1',
        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', WANDB_MODE='disabled',
        PYTORCH_ALLOC_CONF='expandable_segments:True', STAGE2_RUN=str(run),
        STAGE2_STAGE='sft', STAGE2_PARENT=str(parent))
    # Use an actual longest example, two optimizer steps, and no saved probe weights.
    selected = None
    for batch in [4, 2, 1]:
        trial = run / 'capacity' / ('micro' + str(batch))
        trial.mkdir(parents=True, exist_ok=True)
        plan = configuration('sft', parent, run, 1, 'nf4')
        plan['arguments'].update(dataset=[str(folder / 'stress.jsonl')], val_dataset=[],
            max_steps=2, learning_rate=0., warmup_ratio=0., per_device_train_batch_size=batch,
            gradient_accumulation_steps=1, eval_strategy='no', save_strategy='no', report_to=[],
            logging_steps=1, callbacks=['a100_memory_probe'],
            external_plugins=[str(ROOT / 'scripts/a100_memory_probe.py')], output_dir=str(trial / 'trainer'))
        config = trial / 'config.json'
        write_json(config, plan)
        metrics = trial / 'metrics.json'
        with (trial / 'run.log').open('a') as log:
            child = subprocess.Popen([str(ROOT / '.venv-train-fast/bin/python'),
                str(ROOT / 'scripts/stage2_swift_entry.py'), str(config)], cwd=ROOT,
                env=dict(env, A100_PROFILE_METRICS=str(metrics)), stdout=log, stderr=subprocess.STDOUT)
            publish('capacity_probe', child_pid=child.pid, micro_batch=batch)
            code = child.wait()
        if code:
            if 'out of memory' in (trial / 'run.log').read_text(errors='replace').lower():
                continue
            raise RuntimeError('Pilot capacity failed: ' + str(trial / 'run.log'))
        metric = json.loads(metrics.read_text())
        if not metric['is_loaded_in_4bit']:
            raise ValueError('Pilot precision differs from NF4')
        if metric['peak_reserved_GiB'] <= 22:
            selected = batch
            break
    if selected is None:
        raise RuntimeError('No safe RTX4090 batch passed')
    config = configuration('sft', parent, run, 1, 'nf4')
    config['arguments'].update(max_steps=80, learning_rate=args.learning_rate,
        per_device_train_batch_size=selected, gradient_accumulation_steps=16 // selected,
        save_steps=40, save_total_limit=2, logging_steps=1, eval_strategy='no')
    path = run / 'sft_config.json'
    write_json(path, config)
    with (run / 'sft.log').open('a') as log:
        child = subprocess.Popen([str(ROOT / '.venv-train-fast/bin/python'),
            str(ROOT / 'scripts/stage2_swift_entry.py'), str(path)], cwd=ROOT, env=env,
            stdout=log, stderr=subprocess.STDOUT)
        while True:
            publish('training_safety_pilot', child_pid=child.pid, micro_batch=selected,
                    effective_batch=16, max_steps=80)
            try:
                code = child.wait(timeout=20)
                break
            except subprocess.TimeoutExpired:
                pass
    if code:
        publish('failed', returncode=code)
        return
    checkpoints = list((run / 'sft').glob('**/checkpoint-*/trainer_state.json'))
    checkpoint = max(checkpoints, key=lambda p: json.loads(p.read_text())['global_step']).parent
    publish('completed', checkpoint=str(checkpoint), scope='80-step pilot, not full-epoch training')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        # Errors remain visible in the supervisor log; do not overwrite checkpoints.
        print('PILOT_FAILED', type(error).__name__, str(error), flush=True)
        raise
