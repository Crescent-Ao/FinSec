"""Verify a native BF16 model load and short GPU inference on a replica host."""
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    path = ROOT / 'models/Qwen3.5-9B'
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': '请用中文回答：一加一等于几？'}],
                                          tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').to('cuda:0')
    model = AutoModelForImageTextToText.from_pretrained(path, local_files_only=True,
                dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa').eval()
    with torch.inference_mode():
        logits = model(**inputs, logits_to_keep=1).logits
        assert torch.isfinite(logits).all()
        result = model.generate(**inputs, do_sample=False, max_new_tokens=8)
    answer = tokenizer.decode(result[0, inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
    report = {'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'gpu': torch.cuda.get_device_name(), 'dtype': str(next(model.parameters()).dtype),
              'quantized': False, 'forward_logits_finite': True, 'short_generation': answer,
              'peak_allocated_GiB': torch.cuda.max_memory_allocated() / 1024**3}
    (ROOT / 'reports/model_runtime_bf16.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
