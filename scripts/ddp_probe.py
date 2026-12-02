"""ms-swift callback verifying NCCL, synchronized gradients and LoRA updates."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist
from swift.callbacks import TrainerCallback, callbacks_map


def digest_parameters(model, gradients=False):
    digest = hashlib.sha256()
    count = 0
    for name, param in sorted(model.named_parameters()):
        if not param.requires_grad:
            continue
        value = param.grad if gradients else param
        if value is None:
            continue
        value = value.detach().float().cpu().contiguous()
        if not torch.isfinite(value).all():
            raise RuntimeError(f"Non-finite tensor: {name}")
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
        count += 1
    if not count:
        raise RuntimeError("No trainable tensors or gradients found")
    return digest.hexdigest(), count


def gather(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


class DDPProbe(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        assert dist.is_initialized() and dist.get_world_size() == 2
        assert dist.get_backend() == "nccl"
        self.gradient_checks = []
        tensor = torch.tensor([dist.get_rank() + 1.0], device=torch.cuda.current_device())
        dist.all_reduce(tensor)
        assert tensor.item() == 3.0
        self.initial_hash, _ = digest_parameters(self.trainer.model)
        assert len(set(gather(self.initial_hash))) == 1, "Initial weights differ"

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        digest, count = digest_parameters(self.trainer.model, gradients=True)
        digests = gather(digest)
        assert len(set(digests)) == 1, "DDP gradients differ between ranks"
        self.gradient_checks.append({"step": state.global_step + 1, "sha256": digest,
                                     "gradient_tensor_count": count})

    def on_train_end(self, args, state, control, **kwargs):
        digest, count = digest_parameters(self.trainer.model)
        assert digest != self.initial_hash, "Optimizer did not update trainable weights"
        assert len(self.gradient_checks) == state.global_step
        rows = gather({"rank": dist.get_rank(), "logical_gpu": torch.cuda.current_device(),
                       "gpu_name": torch.cuda.get_device_name(), "steps": state.global_step,
                       "parameter_sha256": digest, "trainable_tensor_count": count,
                       "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 1024 ** 3,
                       "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 1024 ** 3})
        assert len({row["parameter_sha256"] for row in rows}) == 1, "Final weights differ"
        if dist.get_rank() == 0:
            report = {"verified_at_utc": datetime.now(timezone.utc).isoformat(),
                      "backend": dist.get_backend(), "world_size": 2,
                      "physical_gpus": [1, 2], "all_reduce_result": 3.0,
                      "gradient_synchronization": "passed", "optimizer_update": "passed",
                      "weight_synchronization": "passed", "ranks": rows,
                      "gradient_checks": self.gradient_checks, "output_dir": args.output_dir,
                      "scope": "two-step short-sample QLoRA; not a throughput benchmark"}
            path = Path(__file__).resolve().parents[1] / "reports" / "ddp_verification.json"
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
            print(f"DDP verification passed: {path}", flush=True)


callbacks_map["ddp_probe"] = DDPProbe
