"""Add a frozen last-token request probe before the local FinSec choice specialist."""
import argparse
from pathlib import Path

import numpy as np
from torch.nn import functional as F

from .choice_specialist import ChoiceSpecialist
from .core import ROOT, digest
from .finsec_gate import FINSEC, REFUSAL, classification_messages


def last_state(backend, request):
    inputs = backend.encode(backend.render(classification_messages(request)), max_length=16384)
    language_model = backend.model.get_base_model().model.language_model
    with backend.torch.inference_mode():
        hidden = language_model(**inputs, use_cache=False).last_hidden_state[0, -1]
    return F.normalize(hidden.float(), dim=0).cpu().numpy()


class ProbedFinSec(ChoiceSpecialist):
    def __init__(self, probe, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with np.load(probe, allow_pickle=False) as data:
            if data['adapter'].item() != digest(FINSEC / 'adapter_model.safetensors'):
                raise ValueError('Request probe was trained against different answer weights')
            self.weight = data['weight']
            self.bias = float(data['bias'])
            self.threshold = float(data['threshold'])
        dimension = self.backend.model.config.get_text_config().hidden_size
        if (self.weight.shape != (dimension,) or not np.isfinite(self.weight).all()
                or not np.isfinite([self.bias, self.threshold]).all()):
            raise ValueError('Invalid request probe')

    def answer(self, text, max_new_tokens=512, *, choices=False):
        if not 1 <= max_new_tokens <= 512:
            raise ValueError('Reply budget must be 1–512 tokens')
        with self.lock:
            self.backend.model.set_adapter('default')
            score = float(last_state(self.backend, text) @ self.weight) + self.bias
            if not np.isfinite(score):
                raise ValueError('Non-finite request score')
            if score > self.threshold:
                return REFUSAL
            return super().answer(text, max_new_tokens=max_new_tokens, choices=choices)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request')
    parser.add_argument('--choices', action='store_true')
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--max-new-tokens', type=int, default=512)
    args = parser.parse_args()
    gate = ROOT / 'outputs/finsec_safety_gate_20261127'
    arm = ROOT / 'outputs/finsec_joint_verified_20261127/safety_sft'
    model = ProbedFinSec(args.probe, gate / 'fresh/training/checkpoint-80',
                         gate / 'response_review/profile.json', arm / 'checkpoint', arm / 'deployment.json')
    print(model.answer(args.request, args.max_new_tokens, choices=args.choices))
