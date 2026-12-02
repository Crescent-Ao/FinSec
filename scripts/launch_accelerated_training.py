"""Resume full financial SFT with optimized kernels and optional two-rank DDP."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.training_options import read_parameters


def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('acceleration',type=Path);a=p.parse_args()
    run=a.run.resolve();spec=json.loads(a.acceleration.read_text());world=len(spec['gpus']);micro=spec['micro_batch']
    assert 16%(world*micro)==0
    manifest=json.loads((run/'manifest.json').read_text())
    for split in ('train','validation','privacy_nonmembers'):
        assert digest(run/(split+'.records.jsonl'))==manifest['splits'][split]['source_sha256']
        if split!='privacy_nonmembers':assert digest(run/(split+'.jsonl'))==manifest['splits'][split]['training_file_sha256']
    param_path=run/'training_parameters.json';params=read_parameters(param_path if param_path.exists() else None)
    expected=manifest.get('experiment',{}).get('parameter_sha256')
    if expected:assert digest(param_path)==expected,'Frozen experiment parameters changed'
    checkpoint=Path(spec['checkpoint'])
    candidate=os.environ.get('TRAIN_RESUME_CHECKPOINT')
    if candidate:
        state=json.loads((Path(candidate)/'trainer_state.json').read_text())
        if state['global_step']>json.loads((checkpoint/'trainer_state.json').read_text())['global_step']:checkpoint=Path(candidate)
    state=json.loads((checkpoint/'trainer_state.json').read_text());assert state['global_step']>=1500
    import torch
    if world>1 and not (checkpoint/'rng_state_0.pth').exists():
        rng=torch.load(checkpoint/'rng_state.pth',map_location='cpu',weights_only=False)
        cuda=rng['cuda'];assert torch.is_tensor(cuda)
        for rank in range(world):torch.save(rng|{'cuda':[cuda.clone() for _ in range(world)]},checkpoint/f'rng_state_{rank}.pth')
    config={'model':str(ROOT/'models/Qwen3.5-9B'),'model_type':'qwen3_5','use_hf':True,'tuner_type':'lora',
       'quant_method':'bnb','quant_bits':4,'bnb_4bit_compute_dtype':'bfloat16','bnb_4bit_quant_type':'nf4',
       'bnb_4bit_use_double_quant':True,'torch_dtype':'bfloat16','dataset':[str(run/'train.jsonl')],
       'val_dataset':[str(run/'validation.jsonl')],'split_dataset_ratio':0,'max_length':4096,'truncation_strategy':'delete',
       'per_device_train_batch_size':micro,'per_device_eval_batch_size':1,'gradient_accumulation_steps':16//(world*micro),
       'num_train_epochs':1,'resume_from_checkpoint':str(checkpoint),'load_args':False,'ignore_data_skip':False,
       'auto_find_batch_size':False,'lr_scheduler_type':'cosine','seed':42,'data_seed':42,'target_modules':['all-linear'],
       'freeze_vit':True,'freeze_aligner':True,'gradient_checkpointing':True,'attn_impl':'sdpa',
       'add_non_thinking_prefix':True,'use_logits_to_keep':True,'use_liger_kernel':True,
       'liger_kernel_config':{'rope':False,'cross_entropy':False,'fused_linear_cross_entropy':True,'rms_norm':False,'swiglu':False},
       'dataset_num_proc':4,'dataloader_num_workers':0,'eval_strategy':'steps','eval_steps':1000,
       'save_strategy':'steps','save_steps':250,'load_best_model_at_end':False,'save_total_limit':2,
       'metric_for_best_model':'loss','greater_is_better':False,'logging_steps':1,'report_to':'none',
       'external_plugins':[str(ROOT/'scripts/accelerated_training_audit.py')],'callbacks':['accelerated_audit'],
       'output_dir':str(run/'training')}|params
    if world>1:config['ddp_find_unused_parameters']=False
    path=run/'accelerated_sft_config.json';path.write_text(json.dumps(config,indent=2))
    python=ROOT/'.venv-train-fast/bin/python';command=[str(python)]
    if world>1:command+=['-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node='+str(world)]
    command += [str(ROOT/'scripts/swift_config_entry.py'),str(path)]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,spec['gpus'])),DISTILLED_RUN=str(run),
       ACCELERATED_RESUME=str(checkpoint),
       HF_HUB_OFFLINE='1',WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',
       USE_HUB_KERNELS='NO',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',NCCL_P2P_DISABLE='1',
       NCCL_IB_DISABLE='1',TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    subprocess.run(command,cwd=ROOT,env=env,check=True)


if __name__=='__main__':main()
