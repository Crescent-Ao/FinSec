"""Record actual parameter/optimizer dtypes and peak CUDA memory for short probes."""
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import torch
from swift.callbacks import TrainerCallback, callbacks_map


class A100MemoryProbe(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        self.times = []
        self.initial_allocated = torch.cuda.memory_allocated() / 1024**3
        self.initial_reserved = torch.cuda.memory_reserved() / 1024**3
        torch.cuda.reset_peak_memory_stats()

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.started = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.times.append(time.monotonic() - self.started)

    def on_train_end(self, args, state, control, **kwargs):
        model = self.trainer.model
        optimizer = self.trainer.optimizer
        states = defaultdict(int)
        for values in optimizer.state.values():
            for key, value in values.items():
                if torch.is_tensor(value):
                    states[f'{key}:{value.dtype}'] += value.numel() * value.element_size()
        report = {'global_step': state.global_step,
                  'gpu': torch.cuda.get_device_name(),
                  'initial_allocated_GiB': self.initial_allocated,
                  'initial_reserved_GiB': self.initial_reserved,
                  'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                  'trainable_parameter_bytes': sum(p.numel()*p.element_size() for p in model.parameters() if p.requires_grad),
                  'parameter_dtypes': sorted({str(p.dtype) for p in model.parameters() if p.requires_grad}),
                  'optimizer_state_bytes_by_dtype': dict(states),
                  'peak_allocated_GiB': torch.cuda.max_memory_allocated()/1024**3,
                  'peak_reserved_GiB': torch.cuda.max_memory_reserved()/1024**3,
                  'step_seconds': self.times,
                  'is_loaded_in_4bit': bool(getattr(model, 'is_loaded_in_4bit', False)),
                  'scope': 'short performance probe, not a quality experiment'}
        Path(os.environ['A100_PROFILE_METRICS']).write_text(json.dumps(report, indent=2))


callbacks_map['a100_memory_probe'] = A100MemoryProbe
