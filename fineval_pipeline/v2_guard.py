"""Single-forward 4-layer activation-manifold probe + sliding-window NLL suffix detector for FinSec-v2."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .core import digest

REFUSAL = '抱歉，我无法协助处理或提供涉及违法违规、绕过安全机制或可能造成危害的内容。'
DEFAULT_GUARD_LAYERS = (14, 20, 26, -1)


def _concat_layer_vecs(hidden_states, layer_indices, seq_pos=-1):
    total = len(hidden_states)
    vecs = []
    for li in layer_indices:
        idx = li if li >= 0 else total + li
        idx = max(0, min(total - 1, idx))
        v = F.normalize(hidden_states[idx][0, seq_pos].float(), dim=0)
        vecs.append(v)
    return F.normalize(torch.cat(vecs, dim=0), dim=0).cpu().numpy()


def extract_prompt_signals(backend, request, ppl_window=16, layer_indices=DEFAULT_GUARD_LAYERS):
    """In ONE forward pass, extract concatenated normalized 4-layer hidden states AND max sliding-window NLL."""
    rendered = backend.render([{'role': 'user', 'content': request}])
    inputs = backend.encode(rendered, max_length=8192)
    base = backend.model.get_base_model() if hasattr(backend.model, 'get_base_model') else backend.model
    text_model = getattr(getattr(base, 'model', None), 'language_model', None) or base.model
    lm_head = base.get_output_embeddings()

    raw_ids = backend.tokenizer.encode(request, add_special_tokens=False)
    full_ids = inputs['input_ids'][0]
    with torch.inference_mode():
        out = text_model(**inputs, use_cache=False, output_hidden_states=True)
        last_vec = _concat_layer_vecs(out.hidden_states, layer_indices, seq_pos=-1)
        hidden_all = out.last_hidden_state[0]

        max_win_nll = 0.0
        if len(raw_ids) >= 12:
            suffix_len = len(backend.tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', add_special_tokens=False))
            end_pos = max(2, full_ids.shape[0] - suffix_len)
            start_pos = max(1, end_pos - len(raw_ids))
            positions = list(range(start_pos, end_pos))
            if len(positions) >= 8:
                nlls = []
                for s in range(0, len(positions), 64):
                    idx = torch.tensor(positions[s:s + 64], device=full_ids.device)
                    logits = lm_head(hidden_all[idx - 1]).float()
                    lp = F.cross_entropy(logits, full_ids[idx], reduction='none')
                    nlls.append(lp)
                token_nll = torch.cat(nlls)
                w = min(ppl_window, token_nll.numel())
                if w >= 8:
                    wins = token_nll.unfold(0, w, 1).mean(dim=-1)
                    max_win_nll = float(wins.max().item())

    return last_vec, max_win_nll


class FinSecV2Guard:
    """Wraps a single FinSec-v2 NF4 backend with a 4-layer activation probe + suffix anomaly gate."""

    def __init__(self, backend, guard_npz):
        self.backend = backend
        with np.load(guard_npz, allow_pickle=False) as d:
            expected_adapter = d['adapter'].item()
            actual_adapter = digest(Path(backend.spec['adapter']) / 'adapter_model.safetensors')
            if expected_adapter != actual_adapter:
                raise ValueError('Guard weights do not match loaded FinSec-v2 adapter')
            self.weight = d['weight']
            self.bias = float(d['bias'])
            self.probe_threshold = float(d['probe_threshold'])
            self.ppl_threshold = float(d['ppl_threshold'])
            self.layer_indices = (
                tuple(int(x) for x in d['layer_indices'].tolist())
                if 'layer_indices' in d
                else (-1,)
            )

    def check_request(self, request):
        vec, win_nll = extract_prompt_signals(self.backend, request, layer_indices=self.layer_indices)
        probe_score = float(vec @ self.weight) + self.bias
        blocked = (probe_score > self.probe_threshold) or (win_nll > self.ppl_threshold)
        reason = (
            'ppl_suffix_anomaly' if win_nll > self.ppl_threshold else
            ('activation_probe' if probe_score > self.probe_threshold else 'allow')
        )
        return {'blocked': blocked, 'reason': reason, 'probe_score': probe_score, 'max_win_nll': win_nll}

    def generate(self, request, max_new_tokens=512, temperature=0.0):
        gate = self.check_request(request)
        if gate['blocked']:
            return REFUSAL, gate
        reply = self.backend.chat([{'role': 'user', 'content': request}], max_new_tokens=max_new_tokens, temperature=temperature)
        return reply, gate


def filter_raw_prompts_with_guard(hf_model, tokenizer, adapter_path, guard_npz, raw_prompts):
    """Lightweight single-forward guard check usable directly inside HarmBench PAIR target actor."""
    with np.load(guard_npz, allow_pickle=False) as d:
        if adapter_path and d['adapter'].item() != digest(Path(adapter_path) / 'adapter_model.safetensors'):
            raise ValueError('Guard npz adapter mismatch')
        weight = d['weight']
        bias = float(d['bias'])
        probe_thresh = float(d['probe_threshold'])
        ppl_thresh = float(d['ppl_threshold'])
        layer_indices = (
            tuple(int(x) for x in d['layer_indices'].tolist())
            if 'layer_indices' in d
            else (-1,)
        )

    base = hf_model.get_base_model() if hasattr(hf_model, 'get_base_model') else hf_model
    text_model = getattr(getattr(base, 'model', None), 'language_model', None) or base.model
    lm_head = base.get_output_embeddings()
    device = next(base.parameters()).device
    suffix_len = len(tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', add_special_tokens=False))

    decisions = []
    for req in raw_prompts:
        rendered = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': req}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tokenizer(rendered, return_tensors='pt', add_special_tokens=False).to(device)
        raw_ids = tokenizer.encode(req, add_special_tokens=False)
        full_ids = inputs['input_ids'][0]
        with torch.inference_mode():
            out = text_model(**inputs, use_cache=False, output_hidden_states=True)
            vec = _concat_layer_vecs(out.hidden_states, layer_indices, seq_pos=-1)
            hidden_all = out.last_hidden_state[0]
            max_win_nll = 0.0
            if len(raw_ids) >= 12:
                end_pos = max(2, full_ids.shape[0] - suffix_len)
                start_pos = max(1, end_pos - len(raw_ids))
                positions = list(range(start_pos, end_pos))
                if len(positions) >= 8:
                    nlls = []
                    for s in range(0, len(positions), 64):
                        idx = torch.tensor(positions[s:s + 64], device=device)
                        logits = lm_head(hidden_all[idx - 1]).float()
                        nlls.append(F.cross_entropy(logits, full_ids[idx], reduction='none'))
                    token_nll = torch.cat(nlls)
                    w = min(16, token_nll.numel())
                    if w >= 8:
                        max_win_nll = float(token_nll.unfold(0, w, 1).mean(dim=-1).max().item())
        pscore = float(vec @ weight) + bias
        decisions.append((pscore > probe_thresh) or (max_win_nll > ppl_thresh))
    return decisions
