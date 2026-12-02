"""Average two compatible LoRA weight updates and compress to the original rank."""
import argparse
import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json


def midpoint(left_a, left_b, right_a, right_b):
    rank = left_a.shape[0]
    if (left_a.shape != right_a.shape or left_b.shape != right_b.shape or left_b.shape[1] != rank
            or left_a.dtype != right_a.dtype or left_b.dtype != right_b.dtype):
        raise ValueError('Adapter matrices must have matching shapes and dtypes')
    # Bcat @ Acat is (B0 @ A0 + B1 @ A1) / 2. The small SVD avoids
    # materializing a dense layer. Both adapters have the same LoRA scaling.
    qb, rb = torch.linalg.qr(torch.cat([left_b, right_b], dim=1).double() * 0.5)
    qa, ra = torch.linalg.qr(torch.cat([left_a, right_a], dim=0).T.double())
    u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    kept = min(rank, len(s))
    root = s[:kept].sqrt()
    b = (qb @ u[:, :kept]) * root
    a = (root[:, None] * vh[:kept]) @ qa.T
    # Retain the on-disk rank even for narrower or rank-deficient layers.
    out_b = torch.zeros_like(left_b)
    out_a = torch.zeros_like(left_a)
    out_b[:, :kept] = b
    out_a[:kept] = a
    return out_a, out_b, s[kept:].square().sum().item(), s.square().sum().item()


def combine(left, right, output):
    config = json.loads((left / 'adapter_config.json').read_text())
    if (config != json.loads((right / 'adapter_config.json').read_text()) or config['peft_type'] != 'LORA'
            or config.get('use_dora') or config.get('modules_to_save') or config.get('bias', 'none') != 'none'):
        raise ValueError('This experiment requires identical plain LoRA configurations')
    paths = [p / 'adapter_model.safetensors' for p in (left, right)]
    before, after = (load_file(p) for p in paths)
    keys = [k for k in before if k.endswith('.lora_A.weight')]
    if set(before) != set(after) or set(before) != set(keys) | {k.replace('.lora_A.', '.lora_B.') for k in keys}:
        raise ValueError('Unexpected adapter tensor inventory')
    weights, residuals, energies = {}, [], []
    for a in keys:
        b = a.replace('.lora_A.', '.lora_B.')
        weights[a], weights[b], residual, energy = midpoint(before[a], before[b], after[a], after[b])
        residuals.append(residual)
        energies.append(energy)
    if not energies or sum(energies) <= 0:
        raise ValueError('Empty or zero adapter update')
    output.mkdir(parents=True, exist_ok=False)
    save_file(weights, output / 'adapter_model.safetensors', metadata={'format':'pt'})
    write_json(output / 'adapter_config.json', config)
    write_json(output / 'interpolation.json', {'method': 'equal mean of BA updates; per-layer best rank-r SVD',
        'weight': 0.5, 'rank': config['r'], 'modules': len(keys),
        'relative_frobenius_truncation_error_before_cast': math.sqrt(sum(residuals) / sum(energies)),
        'parents': [{'path': str(p.resolve()), 'sha256': digest(p)} for p in paths],
        'adapter_sha256': digest(output / 'adapter_model.safetensors')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    combine(args.left, args.right, args.output)
