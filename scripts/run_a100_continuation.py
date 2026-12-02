"""Resume the frozen full-corpus experiment on one A100 with disk limits."""
import fcntl
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_full_finance import latest_checkpoint
from scripts.prepare_full_finance import digest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--method',choices=['qlora','bf16_lora'],default='qlora')
    arguments = parser.parse_args()
    run = arguments.run.resolve()
    source = ROOT/'outputs/full_data'
    checkpoint = ROOT/'outputs/a100_resume_checkpoint6000'
    run.mkdir(parents=True, exist_ok=True)
    lock = (run/'driver.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = run/'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {'stages': {}}
    status.update(driver_pid=os.getpid(), run=str(run), parent_checkpoint=str(checkpoint),method=arguments.method)
    logs = run/'logs'
    logs.mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1',
               HF_HUB_OFFLINE='1', WANDB_MODE='disabled', TOKENIZERS_PARALLELISM='false',
               PYTHONDONTWRITEBYTECODE='1', USE_HUB_KERNELS='NO',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')

    def update(phase):
        status.update(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(),
                      free_disk_GiB=shutil.disk_usage(run).free/1024**3)
        write_json(status_path, status)

    def check_disk():
        if shutil.disk_usage(run).free < 100*1024**3:
            raise RuntimeError('Less than reserved 100 GiB free space')

    def stage(name, command, extra=None):
        if status['stages'].get(name, {}).get('status') == 'passed':
            return
        check_disk()
        update(name)
        entry = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
                 'command': list(map(str,command))}
        status['stages'][name] = entry
        with (logs/(name+'.log')).open('a') as log:
            child = subprocess.Popen(list(map(str,command)), cwd=ROOT, env=env | (extra or {}),
                                     stdout=log, stderr=subprocess.STDOUT)
            entry['pid'] = child.pid
            write_json(status_path, status)
            while child.poll() is None:
                time.sleep(10)
                update(name)
        entry.update(returncode=child.returncode, status='passed' if child.returncode==0 else 'failed',
                     ended_utc=datetime.now(timezone.utc).isoformat())
        write_json(status_path, status)
        if child.returncode:
            raise RuntimeError(name+' failed, inspect '+str(logs/(name+'.log')))

    try:
        check_disk()
        update('verifying_inputs')
        for name in ['train.jsonl','validation.jsonl','train.records.jsonl','validation.records.jsonl',
                     'privacy_nonmembers.records.jsonl','manifest.json','mia_selection.json','longest_probe.jsonl']:
            if not (run/name).exists():
                os.link(source/name, run/name)
        if not (run/'baseline').exists():
            (run/'baseline').symlink_to(source/'baseline', target_is_directory=True)
        manifest = json.loads((run/'manifest.json').read_text())
        for split, entry in manifest['splits'].items():
            assert digest(run/(split+'.records.jsonl')) == entry['source_sha256']
            if split != 'privacy_nonmembers':
                assert digest(run/(split+'.jsonl')) == entry['training_file_sha256']
        model_manifest = json.loads((ROOT/'reports/model_manifest.json').read_text())
        for entry in model_manifest['files']:
            path = ROOT/'models/Qwen3.5-9B'/entry['file']
            assert path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256'], str(path)
        write_json(run/'verified_inputs.json', {'dataset_manifest_sha256': digest(run/'manifest.json'),
                   'model_revision':model_manifest['revision'], 'model_full_hashes':'passed',
                   'disk_reserve_GiB':100,'checkpoint_retention':2})
        # Native single-GPU Trainer expects a single CUDA RNG state tensor.
        import torch
        if not (checkpoint/'rng_state.pth').exists():
            rng = torch.load(checkpoint/'rng_state_0.pth', map_location='cpu', weights_only=False)
            assert isinstance(rng['cuda'], list)
            rng['cuda'] = rng['cuda'][0]
            torch.save(rng, checkpoint/'rng_state.pth')
        assert json.loads((checkpoint/'trainer_state.json').read_text())['global_step'] == 6000
        for archive in ('optimizer.pt','scheduler.pt'):
            import zipfile
            with zipfile.ZipFile(checkpoint/archive) as stream:
                assert stream.testzip() is None
        if not (run/'stress.jsonl').exists():
            long = (run/'longest_probe.jsonl').read_text().strip()
            with (run/'train.jsonl').open() as stream:
                short = min([next(stream).strip() for _ in range(64)], key=len)
            (run/'stress.jsonl').write_text((long+'\n')*72)
            (run/'stress_mixed.jsonl').write_text(''.join((short if i%4==0 else long)+'\n' for i in range(72)))
        prefix = 'a100_bf16' if arguments.method=='bf16_lora' else 'a100'
        for name, mixed in [(prefix+'_4k_uniform',False),(prefix+'_4k_mixed',True)]:
            if not (run/name/'metrics.json').exists():
                command = [ROOT/'.venv-eval/bin/python',ROOT/'scripts/benchmark_training.py',run,
                           '--name',name,'--gpus','0','--micro','12','--global-batch','24','--stress','--liger']
                if mixed:
                    command += ['--stress-file',run/'stress_mixed.jsonl']
                if arguments.method=='bf16_lora':
                    command += ['--no-quantization']
                stage(name, command)
            metrics = json.loads((run/name/'metrics.json').read_text())
            assert max(row['peak_reserved_GiB'] for row in metrics['ranks']) < 74
        original = json.loads((checkpoint/'source_sft_config.json').read_text())
        config = dict(original)
        config.update(model=str(ROOT/'models/Qwen3.5-9B'),dataset=[str(run/'train.jsonl')],
                      val_dataset=[str(run/'validation.jsonl')],output_dir=str(run/'training'),
                      per_device_train_batch_size=12,gradient_accumulation_steps=2,
                      dataset_num_proc=8,save_total_limit=2,
                      external_plugins=[str(ROOT/'scripts/merged_training_audit.py')])
        config.pop('ddp_find_unused_parameters',None)
        if arguments.method=='bf16_lora':
            for name in ('quant_method','quant_bits','bnb_4bit_compute_dtype','bnb_4bit_quant_type','bnb_4bit_use_double_quant'):
                config.pop(name,None)
        tuning_path=run/'memory_tuning.json'
        retained_count=0
        if tuning_path.exists():
            tuning=json.loads(tuning_path.read_text())
            assert tuning['status']=='completed'
            config['per_device_train_batch_size']=tuning['selected']['micro_batch']
            config['gradient_accumulation_steps']=24//config['per_device_train_batch_size']
            retained_count=tuning['selected']['retained_layers']
            for filename in tuning['selected']['validation_metrics']:
                validation=json.loads(Path(filename).read_text())
                assert max(row['peak_reserved_GiB'] for row in validation['ranks'])<=75
        resume = latest_checkpoint(run) or checkpoint
        config['resume_from_checkpoint'] = str(resume)
        write_json(run/'sft_config.json',config)
        training_env = {'MERGED_RUN':str(run),'MERGED_RESUME':str(resume),
                        'EXPECTED_WORLD_SIZE':'1','MINIMUM_FREE_GIB':'100',
                        'EXPECTED_QUANTIZED_BASE':'0' if arguments.method=='bf16_lora' else '1',
                        'RETAIN_ACTIVATION_LAYERS':str(retained_count),'LENGTH_GROUP_REFERENCE_BATCH_SIZE':'12',
                        'HF_DATASETS_CACHE':str(run/'dataset_cache')}
        if not (run/'training/audit.json').exists():
            stage('training',[ROOT/'.venv-train-fast/bin/python',ROOT/'scripts/swift_config_entry.py',run/'sft_config.json'],training_env)
        audit = json.loads((run/'training/audit.json').read_text())
        assert audit['epoch']>=1 and audit['all_training_rows_covered']
        python = ROOT/'.venv-eval/bin/python'
        stage('fineval',[python,ROOT/'scripts/complete_distilled_finance.py',run,'--baseline',run/'baseline',
                         '--result-prefix','a100_full_continuation','--gpu','0'])
        stage('privacy',[python,'-m','fineval_pipeline','--config',run/'evaluation.yaml','run',
                         '--models','M0','M1','--tasks','privacy'])
        stage('agent_diagnostic',[python,'-m','fineval_pipeline','--config',run/'evaluation.yaml','run',
                                  '--models','M1','--tasks','agent'])
        update('completed')
    except BaseException as error:
        status['error']=str(error)
        update('failed')
        raise


if __name__=='__main__':
    main()
