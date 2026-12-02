"""Inspect the isolated training environment and its GPU without loading weights."""
import importlib.metadata
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    packages = ["ms-swift", "torch", "torchvision", "transformers", "peft", "trl",
                "bitsandbytes", "accelerate", "datasets", "huggingface-hub"]
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpus": [],
    }
    if not report["cuda_available"]:
        raise RuntimeError("CUDA is unavailable; run this check with host GPU access.")
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        x = torch.ones((128, 128), device=index, dtype=torch.bfloat16)
        assert (x @ x).float().mean().item() == 128
        report["gpus"].append({"logical_index": index, "name": props.name,
                               "total_bytes": props.total_memory,
                               "bf16_supported": torch.cuda.is_bf16_supported()})
    model_dir = ROOT / "models" / "Qwen3.5-9B"
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "请用中文回答：一加一等于几？"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    report["model"] = {"path": str(model_dir), "model_type": config.model_type,
                       "vocab_size": len(tokenizer), "chat_template_ok": bool(prompt)}
    (ROOT / "reports" / "environment.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
