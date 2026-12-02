"""Run an isolated throughput/memory probe with the same global batch 16."""
import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(); p.add_argument('work', type=Path); p.add_argument('--name', required=True)
    p.add_argument('--gpus', default='0'); p.add_argument('--micro', type=int, default=1)
    p.add_argument('--reference', action='store_true'); p.add_argument('--liger', action='store_true')
    p.add_argument('--stress', action='store_true')
    p.add_argument('--stress-file', type=Path)
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--global-batch', type=int, default=16)
    p.add_argument('--no-quantization', action='store_true')
    p.add_argument('--retain-activation-layers', type=int, default=0)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--max-length', type=int, default=4096)
    a = p.parse_args()
    assert a.rank in (8, 16)
    world = len(a.gpus.split(',')); assert a.global_batch % (world*a.micro) == 0
    directory = a.work/a.name; directory.mkdir()
    python = ROOT/('.venv/bin/python' if a.reference else '.venv-train-fast/bin/python')
    command = [str(python)]
    if world>1: command += ['-m','torch.distributed.run','--nproc_per_node',str(world),'--master_port','29743']
    command += [str(ROOT/'.venv/lib/python3.11/site-packages/swift/cli/sft.py'),
                '--model',str(ROOT/'models/Qwen3.5-9B'),'--model_type','qwen3_5','--use_hf','true',
                '--tuner_type','lora','--quant_method','bnb','--quant_bits','4',
                '--bnb_4bit_compute_dtype','bfloat16','--bnb_4bit_quant_type','nf4','--bnb_4bit_use_double_quant','true',
                '--torch_dtype','bfloat16','--dataset',str(a.stress_file or a.work/('stress.jsonl' if a.stress else 'performance.jsonl')),
                '--split_dataset_ratio','0','--max_steps','2' if a.stress else '8','--max_length','4096','--truncation_strategy','delete',
                '--per_device_train_batch_size',str(a.micro),'--gradient_accumulation_steps',str(a.global_batch//(world*a.micro)),
                '--learning_rate','0.00002','--warmup_ratio','0','--lr_scheduler_type','constant',
                '--lora_rank',str(a.rank),'--lora_alpha',str(2*a.rank),'--lora_dropout','0.05','--target_modules','all-linear',
                '--freeze_vit','true','--freeze_aligner','true','--gradient_checkpointing','true',
                '--attn_impl','sdpa','--add_non_thinking_prefix','true','--use_logits_to_keep','true',
                '--use_liger_kernel',str(a.liger).lower(),'--dataset_num_proc','1','--dataloader_num_workers','0',
                '--eval_strategy','no','--save_strategy','no','--load_best_model_at_end','false',
                '--logging_steps','1','--report_to','none','--seed','42','--data_seed','42',
                '--external_plugins',str(ROOT/'scripts/performance_probe.py'),'--callbacks','performance_probe',
                '--output_dir',str(directory/'training')]
    if world>1: command += ['--ddp_find_unused_parameters','false']
    if a.liger:
        command += ['--liger_kernel_config', json.dumps({'rope':False,'cross_entropy':False,
                    'fused_linear_cross_entropy':True,'rms_norm':False,'swiglu':False})]
    entry = command.index(str(ROOT/'.venv/lib/python3.11/site-packages/swift/cli/sft.py'))
    raw = command[entry+1:]; config = {}
    for key, value in zip(raw[::2],raw[1::2]):
        try: value = json.loads(value)
        except ValueError: pass
        name = key.removeprefix('--')
        if name in ('dataset','target_modules','external_plugins','callbacks'): value = [value]
        config[name] = value
    if a.no_quantization:
        for name in ('quant_method','quant_bits','bnb_4bit_compute_dtype','bnb_4bit_quant_type','bnb_4bit_use_double_quant'):
            config.pop(name,None)
    if a.adapter:
        config['adapters'] = [str(a.adapter.resolve())]
        config['load_args'] = False
    config['max_length'] = a.max_length
    config['gradient_checkpointing_kwargs'] = {'use_reentrant': False}
    config_path = directory/'sft_config.json'; config_path.write_text(json.dumps(config,indent=2))
    command = command[:entry]+[str(ROOT/'scripts/swift_config_entry.py'),str(config_path)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus, HF_HUB_OFFLINE='1', WANDB_MODE='disabled',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', USE_HUB_KERNELS='NO',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', NCCL_P2P_DISABLE='1',NCCL_IB_DISABLE='1',
               TORCH_NCCL_ASYNC_ERROR_HANDLING='1',PERFORMANCE_PROBE_RESULT=str(directory/'metrics.json'))
    env['RETAIN_ACTIVATION_LAYERS'] = str(a.retain_activation_layers)
    (directory/'command.json').write_text(json.dumps(command,indent=2))
    with (directory/'run.log').open('w') as log:
        completed = subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    (directory/'exit_code.txt').write_text(str(completed.returncode)+'\n')
    raise SystemExit(completed.returncode)


if __name__=='__main__': main()
