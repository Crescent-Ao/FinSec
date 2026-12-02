"""Audit the examples actually preprocessed by Swift and CUDA training peaks."""
import json
import os
import math
import shutil
from pathlib import Path

import torch
from swift.callbacks import TrainerCallback, callbacks_map


class DistilledTrainingAudit(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        trainer = self.trainer
        run = Path(os.environ['DISTILLED_RUN'])
        manifest = json.loads((run/'manifest.json').read_text())
        probe = os.environ.get('DISTILLED_PROBE') == '1'
        expected = 1 if probe else manifest['splits']['train']['rows']
        if len(trainer.train_dataset) != expected:
            raise ValueError('Swift dropped or added training examples')
        if not probe and len(trainer.eval_dataset) != manifest['splits']['validation']['rows']:
            raise ValueError('Swift dropped or added validation examples')
        torch.cuda.reset_peak_memory_stats()
        self.report = {'probe': probe, 'train_rows': len(trainer.train_dataset),
                       'validation_rows': 0 if probe else len(trainer.eval_dataset),
                       'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
                       'trainable_parameters': sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)}

    def on_train_end(self, args, state, control, **kwargs):
        self.report.update(global_step=state.global_step, epoch=state.epoch,
                           peak_allocated_GiB=torch.cuda.max_memory_allocated()/1024**3,
                           peak_reserved_GiB=torch.cuda.max_memory_reserved()/1024**3)
        Path(os.environ['DISTILLED_AUDIT']).write_text(json.dumps(self.report, indent=2))

    def on_step_end(self, args, state, control, **kwargs):
        # Always evaluate/save the last partial checkpoint interval in long runs.
        if not self.report['probe'] and state.global_step >= state.max_steps:
            control.should_evaluate = True
            control.should_save = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key in ('loss', 'grad_norm', 'eval_loss'):
            if key in (logs or {}) and not math.isfinite(float(logs[key])):
                raise FloatingPointError('Nonfinite '+key)

    def on_save(self, args, state, control, **kwargs):
        if shutil.disk_usage(args.output_dir).free < 20*1024**3:
            raise RuntimeError('Checkpoint saved, but less than 20 GiB remains; resume after freeing space')


callbacks_map['distilled_audit'] = DistilledTrainingAudit
