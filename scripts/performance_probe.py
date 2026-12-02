"""Measure synchronized optimizer-step time; probe weights are discarded."""
import hashlib
import json
import os
import statistics
import time
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from swift.callbacks import TrainerCallback, callbacks_map


def sampled_hash(model, gradients=False):
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if not p.requires_grad: continue
        value = p.grad if gradients else p
        if value is None: continue
        x = value.detach().flatten()[:256].float().cpu().contiguous()
        if not torch.isfinite(x).all(): raise ValueError('Nonfinite probe tensor')
        h.update(name.encode()); h.update(x.numpy().tobytes())
    return h.hexdigest()


class PerformanceProbe(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from scripts.activation_checkpoint_policy import retain_layer_activations
        self.retained_layers = retain_layer_activations(self.trainer.model,int(os.environ.get('RETAIN_ACTIVATION_LAYERS','0')))
        self.times = []; self.initial = sampled_hash(self.trainer.model)
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        torch.cuda.reset_peak_memory_stats()

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize(); self.started = time.monotonic()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if state.global_step == 0 and self.world > 1:
            values = [None]*self.world
            dist.all_gather_object(values, sampled_hash(self.trainer.model, gradients=True))
            if len(set(values)) != 1: raise RuntimeError('DDP gradients are not synchronized')

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize(); self.times.append(time.monotonic()-self.started)

    def on_train_end(self, args, state, control, **kwargs):
        final = sampled_hash(self.trainer.model)
        if final == self.initial: raise RuntimeError('Probe did not update weights')
        if self.world > 1:
            values = [None]*self.world; dist.all_gather_object(values, final)
            if len(set(values)) != 1: raise RuntimeError('DDP weights are not synchronized')
        row = {'rank': dist.get_rank() if self.world > 1 else 0,
               'peak_allocated_GiB': torch.cuda.max_memory_allocated()/1024**3,
               'peak_reserved_GiB': torch.cuda.max_memory_reserved()/1024**3}
        ranks = [row]
        if self.world > 1: ranks = [None]*self.world; dist.all_gather_object(ranks, row)
        if row['rank'] == 0:
            result = {'world_size': self.world, 'micro_batch': args.per_device_train_batch_size,
                      'retained_activation_layers': self.retained_layers,
                      'gradient_accumulation': args.gradient_accumulation_steps,
                      'effective_batch': self.world*args.per_device_train_batch_size*args.gradient_accumulation_steps,
                      'step_seconds': self.times, 'steady_median_step_seconds': statistics.median(self.times[2:] or self.times),
                      'ranks': ranks, 'gradient_and_weight_sync': 'verified' if self.world>1 else 'single_gpu',
                      'scope': 'performance only; not a financial training checkpoint'}
            Path(os.environ['PERFORMANCE_PROBE_RESULT']).write_text(json.dumps(result, indent=2))


callbacks_map['performance_probe'] = PerformanceProbe
