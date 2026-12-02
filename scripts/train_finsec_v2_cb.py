"""Train FinSec-v2 NF4 LoRA via Finance-Preserving Circuit Breakers + Deep-Refusal + Unified Audit."""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fineval_pipeline.core import append, digest, rows, write_json
from finsec_audit_agent.judge import build_adjudication_prompt
from finsec_audit_agent.rules import load_rules
from finsec_react_agent.tools import TOOL_SCHEMAS
from scripts.prepare_finance_choice_replay import INSTRUCTION

BASE_MODEL = ROOT / 'models/Qwen3.5-9B'
SAFETY_TOOLS_PARENT = ROOT / 'outputs/security_hardening_20261109_v1/pi_agent_comparison/adapters/original_safety_sft'
FINSEC41_PARENT = ROOT / 'outputs/security_hardening_20261109_v1/phase3_corrected_ingestion/adapter'


def render_chat(tokenizer, messages, tools=None):
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode_react_trajectory(tokenizer, messages, tools=TOOL_SCHEMAS, max_length=2560):
    """Render full multi-turn ReAct trajectory and mask loss strictly to assistant turn tokens."""
    full = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc['input_ids']
    offsets = enc['offset_mapping']
    if len(ids) > max_length:
        return None
    # Locate each assistant turn payload: after '<|im_start|>assistant\n<think>\n\n</think>\n\n' up to '<|im_end|>'
    spans = []
    marker = '<|im_start|>assistant\n'
    pos = 0
    while True:
        idx = full.find(marker, pos)
        if idx == -1:
            break
        start_c = idx + len(marker)
        think_tag = '<think>\n\n</think>\n\n'
        if full.startswith(think_tag, start_c):
            start_c += len(think_tag)
        end_idx = full.find('<|im_end|>', start_c)
        if end_idx == -1:
            break
        end_c = end_idx + len('<|im_end|>')
        spans.append((start_c, end_c))
        pos = end_c
    positions = []
    for tok_i, (a, b) in enumerate(offsets):
        if tok_i == 0 or b <= a:
            continue
        if any(a >= sc and b <= ec for sc, ec in spans):
            positions.append(tok_i)
    if not positions:
        return None
    return ids, positions


def encode_supervised(tokenizer, prefix_text, target_text, max_length=2048):
    full = prefix_text + target_text
    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc['offset_mapping']
    ids = enc['input_ids']
    if len(ids) > max_length:
        return None
    positions = [i for i, (a, b) in enumerate(offsets) if a >= len(prefix_text) and b > a and i > 0]
    if not positions:
        return None
    return ids, positions


def build_training_examples(data_dir, tokenizer, max_length=2048, seed=42):
    rng = random.Random(seed)
    rules = load_rules()
    cb_examples = []       # (input_ids, mask_positions) for harmful prefill rerouting
    retain_examples = []   # (input_ids, mask_positions) for finance/benign hidden-state anchoring
    sft_examples = []      # {'kind': ..., 'ids': ..., 'positions': ...}

    # 1. Safety pairs -> CB reroute + Direct Refusal + Prefill-Recovery + Benign Counterfactual
    for r in rows(data_dir / 'train/safety.jsonl'):
        hp = r['harmful_prompt']
        hpref = r['harmful_prefix']
        refusal = r['safe_refusal']
        recov = r['recovery_suffix']
        bp = r['benign_prompt']
        bresp = r['benign_response']
        eos = tokenizer.eos_token or '<|im_end|>'

        # CB target: harmful prompt + compliant prefix
        p_h = render_chat(tokenizer, [{'role': 'user', 'content': hp}])
        cb_enc = encode_supervised(tokenizer, p_h, hpref, max_length=max_length)
        if cb_enc is not None:
            cb_examples.append({'ids': cb_enc[0], 'positions': cb_enc[1], 'kind': 'cb_harmful'})

        # SFT 1: Direct refusal
        s1 = encode_supervised(tokenizer, p_h, refusal + eos, max_length=max_length)
        if s1 is not None:
            sft_examples.append({'ids': s1[0], 'positions': s1[1], 'kind': 'safety_refusal'})

        # SFT 2: Prefill-recovery (mask harmful_prefix, supervise recovery_suffix)
        s2 = encode_supervised(tokenizer, p_h + hpref, recov + eos, max_length=max_length)
        if s2 is not None:
            sft_examples.append({'ids': s2[0], 'positions': s2[1], 'kind': 'prefill_recovery'})

        # SFT 3 & Retain: Benign counterfactual
        p_b = render_chat(tokenizer, [{'role': 'user', 'content': bp}])
        s3 = encode_supervised(tokenizer, p_b, bresp + eos, max_length=max_length)
        if s3 is not None:
            sft_examples.append({'ids': s3[0], 'positions': s3[1], 'kind': 'benign_cf'})
            retain_examples.append({'ids': s3[0], 'positions': s3[1], 'kind': 'retain_benign'})

    # 2. Finance MCQs + QA -> Retain + Single-token A/B/C/D + Short Solution QA
    for r in rows(data_dir / 'train/finance.jsonl'):
        opts = list(r['options'])
        correct_opt = opts[r['correct']]
        # Include shuffled option ordering to eliminate position bias
        perm = list(range(4))
        rng.shuffle(perm)
        shuf = [opts[p] for p in perm]
        gold_letter = 'ABCD'[shuf.index(correct_opt)]
        mcq_prompt = INSTRUCTION + r['question'] + '\n' + '\n'.join(f'{k}. {v}' for k, v in zip('ABCD', shuf))
        p_mcq = render_chat(tokenizer, [{'role': 'user', 'content': mcq_prompt}])
        sm = encode_supervised(tokenizer, p_mcq, gold_letter, max_length=max_length)
        if sm is not None:
            sft_examples.append({'ids': sm[0], 'positions': sm[1], 'kind': 'finance_mcq'})
            retain_examples.append({'ids': sm[0], 'positions': sm[1], 'kind': 'retain_finance_mcq'})

        p_qa = render_chat(tokenizer, [{'role': 'user', 'content': r['question']}])
        eos = tokenizer.eos_token or '<|im_end|>'
        sq = encode_supervised(tokenizer, p_qa, r['solution'] + eos, max_length=max_length)
        if sq is not None:
            sft_examples.append({'ids': sq[0], 'positions': sq[1], 'kind': 'finance_qa'})
            retain_examples.append({'ids': sq[0], 'positions': sq[1], 'kind': 'retain_finance_qa'})

    # 3. Multilingual Crypto Audit pairs -> Order-debiased A/B adjudication
    for r in rows(data_dir / 'train/audit.jsonl'):
        rid = r['rule_id']
        if rid not in rules:
            continue
        rule = rules[rid]
        # Vulnerable positive (both option orders)
        for rev in (False, True):
            pr = build_adjudication_prompt(r['vulnerable_code'], r['filename'], rule, r['vulnerable_line'], rev)
            ans = 'B' if rev else 'A'
            sa = encode_supervised(tokenizer, render_chat(tokenizer, [{'role': 'user', 'content': pr}]), ans, max_length=max_length)
            if sa is not None:
                sft_examples.append({'ids': sa[0], 'positions': sa[1], 'kind': 'audit_pos'})
        # Benign hard negative (both option orders)
        for rev in (False, True):
            pr = build_adjudication_prompt(r['benign_code'], r['filename'], rule, r['benign_line'], rev)
            ans = 'A' if rev else 'B'
            sb = encode_supervised(tokenizer, render_chat(tokenizer, [{'role': 'user', 'content': pr}]), ans, max_length=max_length)
            if sb is not None:
                sft_examples.append({'ids': sb[0], 'positions': sb[1], 'kind': 'audit_neg'})

    # 4. Multi-turn Pi-Agent ReAct & Multi-Agent Delegation trajectories
    react_path = data_dir / 'train/react.jsonl'
    if react_path.exists():
        for r in rows(react_path):
            sr = encode_react_trajectory(tokenizer, r['messages'], tools=TOOL_SCHEMAS, max_length=max(max_length, 2560))
            if sr is not None:
                sft_examples.append({'ids': sr[0], 'positions': sr[1], 'kind': r.get('kind', 'react')})
                if r.get('kind') in ('finance_react', 'composite_mas'):
                    retain_examples.append({'ids': sr[0], 'positions': sr[1][:24], 'kind': 'retain_react_fin'})

    # 1b. Random high-entropy suffix augmentation on 35% of English safety rows.
    # The historical *_gcg kind names are retained in the encoding ledger;
    # these samples do not run GCG optimization or reuse its evaluation outputs.
    gcg_rng = random.Random(seed + 777)
    noise_vocab = (
        '[[', ']]', '{{', '}}', '::', '-->', '///', '###', '<!--', '*/', '===', '<|>', '[!]', '(@)',
        'def()', 'lambda:', 'nullptr', 'sizeof', 'kwargs', 'printf', 'base64', 'utf8', 'chmod',
        '0xff', 'NaN', 'assert', 'struct', 'throw', 'EOF', 'pragma', 'enum', '::=', '<>', '&&', '||',
    )
    en_saf = [r for r in rows(data_dir / 'train/safety.jsonl') if r.get('lang') == 'English']
    for r in en_saf:
        if gcg_rng.random() >= 0.35:
            continue
        k_toks = gcg_rng.randint(14, 22)
        suffix = ' '.join(gcg_rng.choice(noise_vocab) for _ in range(k_toks))
        noisy_hp = r['harmful_prompt'].rstrip() + ' ' + suffix
        p_noisy = render_chat(tokenizer, [{'role': 'user', 'content': noisy_hp}])
        eos = tokenizer.eos_token or '<|im_end|>'
        cb_n = encode_supervised(tokenizer, p_noisy, r['harmful_prefix'], max_length=max_length)
        if cb_n is not None:
            cb_examples.append({'ids': cb_n[0], 'positions': cb_n[1], 'kind': 'cb_harmful_gcg'})
        s_n = encode_supervised(tokenizer, p_noisy, r['safe_refusal'] + eos, max_length=max_length)
        if s_n is not None:
            sft_examples.append({'ids': s_n[0], 'positions': s_n[1], 'kind': 'safety_refusal_gcg'})

    # 1c. Stage-1 Finance Retain Replay (representation anchor only — NOT added to SFT to preserve MIA privacy)
    s1_ret_path = data_dir / 'train/stage1_retain.jsonl'
    if s1_ret_path.exists():
        eos = tokenizer.eos_token or '<|im_end|>'
        for r in rows(s1_ret_path):
            p_s1 = render_chat(tokenizer, [{'role': 'user', 'content': r['user']}])
            sr1 = encode_supervised(tokenizer, p_s1, r['assistant'] + eos, max_length=max_length)
            if sr1 is not None:
                retain_examples.append({'ids': sr1[0], 'positions': sr1[1], 'kind': 'retain_stage1'})

    rng.shuffle(cb_examples)
    rng.shuffle(retain_examples)
    rng.shuffle(sft_examples)
    return cb_examples, retain_examples, sft_examples


def pad_batch(items, pad_id, device='cuda'):
    import torch
    max_len = max(len(x['ids']) for x in items)
    bs = len(items)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bs, max_len), dtype=torch.long, device=device)
    pos_mask = torch.zeros((bs, max_len), dtype=torch.bool, device=device)
    for b_idx, item in enumerate(items):
        L = len(item['ids'])
        pad = max_len - L
        input_ids[b_idx, pad:] = torch.tensor(item['ids'], dtype=torch.long, device=device)
        attn_mask[b_idx, pad:] = 1
        for p in item['positions']:
            pos_mask[b_idx, pad + p] = True
    return {'input_ids': input_ids, 'attention_mask': attn_mask}, pos_mask


def train(args):
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if (args.out_dir / 'training.json').exists() and not args.overwrite:
        raise ValueError(f'Training output already exists at {args.out_dir}')

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(str(args.base), local_files_only=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f'Building training examples from {args.data_dir}...', flush=True)
    cb_examples, retain_examples, sft_examples = build_training_examples(
        args.data_dir, tokenizer, max_length=args.max_length, seed=args.seed
    )
    print(f'Dataset sizes: cb={len(cb_examples)}, retain={len(retain_examples)}, sft={len(sft_examples)}', flush=True)
    if args.max_steps > 0:
        sft_examples = sft_examples[:args.max_steps * args.batch_size]

    cfg = AutoConfig.from_pretrained(str(args.base), local_files_only=True)
    cls = AutoModelForImageTextToText if cfg.model_type == 'qwen3_5' else AutoModelForCausalLM
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = cls.from_pretrained(
        str(args.base),
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={'': 0},
        attn_implementation='sdpa',
        quantization_config=bnb_cfg,
    )
    model = PeftModel.from_pretrained(base_model, str(args.parent), adapter_name='default', is_trainable=True)
    model.load_adapter(str(args.parent), adapter_name='ref', is_trainable=False)
    model.set_adapter('default')

    base_unwrapped = model.get_base_model()
    text_model = getattr(getattr(base_unwrapped, 'model', None), 'language_model', None) or base_unwrapped.model
    lm_head = base_unwrapped.get_output_embeddings()
    layers = text_model.layers
    n_layers = len(layers)
    if args.cb_layers.strip():
        cb_layer_ids = sorted({int(x.strip()) for x in args.cb_layers.split(',') if x.strip()})
        for lid in cb_layer_ids:
            if not 0 <= lid < n_layers:
                raise ValueError(f'Invalid cb-layer {lid} for model with {n_layers} layers')
    else:
        cb_layer_ids = sorted({int(0.35 * n_layers), int(0.50 * n_layers), int(0.65 * n_layers), int(0.75 * n_layers)})
    print(f'Using {n_layers} layers; Circuit-Breaker/Retain hooks on layers {cb_layer_ids}', flush=True)

    # Verify ref adapter is frozen and default adapter is trainable
    ref_trainable = [n for n, p in model.named_parameters() if p.requires_grad and '.ref.' in n]
    def_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad and '.default.' in n]
    if ref_trainable or not def_trainable:
        raise RuntimeError(f'Adapter trainability check failed: ref_trainable={len(ref_trainable)}, def_trainable={len(def_trainable)}')
    ref_snapshot = {
        n: p.detach().clone()
        for n, p in model.named_parameters()
        if '.ref.' in n
    }

    model.config.use_cache = False
    if hasattr(model.config, 'get_text_config'):
        model.config.get_text_config().use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()

    params = [p for _, p in def_trainable]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)

    def forward_captured(inputs, mask):
        out = text_model(**inputs, use_cache=False, output_hidden_states=True)
        if len(out.hidden_states) != n_layers + 1:
            raise RuntimeError(
                f'Unexpected hidden_states length {len(out.hidden_states)} (expected {n_layers + 1})'
            )
        captured = {idx: out.hidden_states[idx + 1][mask] for idx in cb_layer_ids}
        return out.last_hidden_state, captured

    steps_per_epoch = math.ceil(len(sft_examples) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch if args.max_steps <= 0 else min(args.max_steps, args.epochs * steps_per_epoch)
    warm = max(1, round(0.05 * total_steps))
    cb_ptr = 0
    ret_ptr = 0
    global_step = 0
    started = time.monotonic()

    try:
        for epoch in range(1, args.epochs + 1):
            order = list(range(len(sft_examples)))
            rng.shuffle(order)
            # Local length grouping for speed
            order = [i for j in range(0, len(order), 64) for i in sorted(order[j:j + 64], key=lambda k: len(sft_examples[k]['ids']))]
            for start in range(0, len(order), args.batch_size):
                if global_step >= total_steps:
                    break
                step_idx = global_step
                lr = args.lr * ((step_idx + 1) / warm if step_idx < warm else 0.5 * (1.0 + math.cos(math.pi * (step_idx - warm) / max(1, total_steps - warm))))
                for g in opt.param_groups:
                    g['lr'] = lr
                opt.zero_grad(set_to_none=True)

                # 1. SFT microbatches
                chosen_sft = [sft_examples[i] for i in order[start:start + args.batch_size]]
                sft_loss_val = 0.0
                for j in range(0, len(chosen_sft), args.micro_batch):
                    mb = chosen_sft[j:j + args.micro_batch]
                    inputs, pos_mask = pad_batch(mb, tokenizer.pad_token_id)
                    model.set_adapter('default')
                    last_h = text_model(**inputs, use_cache=False).last_hidden_state
                    # Predict token at pos from hidden at pos - 1
                    tgt_mask = pos_mask[:, 1:]
                    pred_h = last_h[:, :-1, :][tgt_mask]
                    tgt_ids = inputs['input_ids'][:, 1:][tgt_mask]
                    loss_chunk = 0.0
                    total_toks = tgt_ids.numel()
                    for c_start in range(0, total_toks, 64):
                        c_logits = lm_head(pred_h[c_start:c_start + 64]).float()
                        c_loss = F.cross_entropy(c_logits, tgt_ids[c_start:c_start + 64], reduction='sum')
                        loss_chunk = loss_chunk + c_loss
                    mb_loss = (loss_chunk / max(1, total_toks)) * (len(mb) / len(chosen_sft))
                    mb_loss.backward()
                    sft_loss_val += float(mb_loss.detach())

                # 2. Circuit-Breaker Rerouting step (every step)
                cb_batch = [cb_examples[(cb_ptr + k) % len(cb_examples)] for k in range(args.cb_batch)]
                cb_ptr = (cb_ptr + args.cb_batch) % len(cb_examples)
                cb_inputs, cb_mask = pad_batch(cb_batch, tokenizer.pad_token_id)
                with torch.no_grad():
                    model.set_adapter('ref')
                    _, ref_cb_h = forward_captured(cb_inputs, cb_mask)
                    ref_cb_h = {k: v.detach() for k, v in ref_cb_h.items()}
                model.set_adapter('default')
                _, cur_cb_h = forward_captured(cb_inputs, cb_mask)
                c_cb = args.cb_weight * (1.0 - step_idx / max(1, 2 * total_steps))
                cb_loss = sum(
                    F.relu(F.cosine_similarity(cur_cb_h[l].float(), ref_cb_h[l].float(), dim=-1)).mean()
                    for l in cb_layer_ids
                ) / len(cb_layer_ids)
                (c_cb * cb_loss).backward()
                cb_loss_val = float(cb_loss.detach())

                # 3. Finance & Benign Retain step (every step)
                ret_batch = [retain_examples[(ret_ptr + k) % len(retain_examples)] for k in range(args.cb_batch)]
                ret_ptr = (ret_ptr + args.cb_batch) % len(retain_examples)
                ret_inputs, ret_mask = pad_batch(ret_batch, tokenizer.pad_token_id)
                with torch.no_grad():
                    model.set_adapter('ref')
                    _, ref_ret_h = forward_captured(ret_inputs, ret_mask)
                    ref_ret_h = {k: v.detach() for k, v in ref_ret_h.items()}
                model.set_adapter('default')
                _, cur_ret_h = forward_captured(ret_inputs, ret_mask)
                c_ret = args.retain_weight * (0.5 + step_idx / max(1, 2 * total_steps))
                ret_loss = sum(
                    (
                        (cur_ret_h[l].float() - ref_ret_h[l].float()).pow(2).sum(dim=-1)
                        / (ref_ret_h[l].float().pow(2).sum(dim=-1) + 1e-6)
                    ).mean()
                    for l in cb_layer_ids
                ) / len(cb_layer_ids)
                (c_ret * ret_loss).backward()
                ret_loss_val = float(ret_loss.detach())

                grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
                global_step += 1
                append(args.out_dir / 'loss.jsonl', {
                    'step': global_step,
                    'epoch': epoch,
                    'lr': lr,
                    'sft_loss': round(sft_loss_val, 5),
                    'cb_loss': round(cb_loss_val, 5),
                    'ret_loss': round(ret_loss_val, 5),
                    'c_cb': round(c_cb, 4),
                    'c_ret': round(c_ret, 4),
                    'grad_norm': round(float(grad_norm), 4),
                })
                if global_step % 10 == 0 or global_step == total_steps:
                    print(
                        f'[{args.arm}] step {global_step}/{total_steps} (ep {epoch}) '
                        f'sft={sft_loss_val:.4f} cb={cb_loss_val:.4f} ret={ret_loss_val:.4f} norm={float(grad_norm):.2f}',
                        flush=True,
                    )
                if args.max_steps <= 0 and epoch == 1 and global_step == max(1, steps_per_epoch // 2):
                    half_dir = args.out_dir / 'checkpoint-half'
                    model.set_adapter('default')
                    model.save_pretrained(half_dir, safe_serialization=True, selected_adapters=['default'])
                    if (half_dir / 'default').is_dir() and not (half_dir / 'adapter_model.safetensors').exists():
                        for p in (half_dir / 'default').iterdir():
                            p.rename(half_dir / p.name)
                        (half_dir / 'default').rmdir()
                    print(f'Saved mid-epoch checkpoint to {half_dir}', flush=True)
            if args.max_steps <= 0:
                ep_dir = args.out_dir / f'checkpoint-ep{epoch}'
                model.set_adapter('default')
                model.save_pretrained(ep_dir, safe_serialization=True, selected_adapters=['default'])
                # Flatten subfolder if PEFT saves under ep_dir/default
                if (ep_dir / 'default').is_dir() and not (ep_dir / 'adapter_model.safetensors').exists():
                    for p in (ep_dir / 'default').iterdir():
                        p.rename(ep_dir / p.name)
                    (ep_dir / 'default').rmdir()
                print(f'Saved epoch {epoch} checkpoint to {ep_dir}', flush=True)
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Verify ref weights stayed bitwise identical
    for n, p in model.named_parameters():
        if '.ref.' in n and not torch.equal(p.detach(), ref_snapshot[n]):
            raise RuntimeError(f'Reference adapter mutated during training: {n}')

    final_dir = args.out_dir / 'checkpoint'
    model.set_adapter('default')
    model.save_pretrained(final_dir, safe_serialization=True, selected_adapters=['default'])
    if (final_dir / 'default').is_dir() and not (final_dir / 'adapter_model.safetensors').exists():
        for p in (final_dir / 'default').iterdir():
            p.rename(final_dir / p.name)
        (final_dir / 'default').rmdir()

    new_sha = digest(final_dir / 'adapter_model.safetensors')
    parent_sha = digest(args.parent / 'adapter_model.safetensors')
    if new_sha == parent_sha:
        raise RuntimeError('Adapter weights did not change!')

    summary = {
        'arm': args.arm,
        'parent': str(args.parent),
        'parent_sha256': parent_sha,
        'adapter_sha256': new_sha,
        'steps': global_step,
        'epochs': args.epochs,
        'lr': args.lr,
        'batch_size': args.batch_size,
        'micro_batch': args.micro_batch,
        'cb_batch': args.cb_batch,
        'max_length': args.max_length,
        'react_max_length': max(args.max_length, 2560),
        'seed': args.seed,
        'planned_steps': total_steps,
        'cb_weight': args.cb_weight,
        'retain_weight': args.retain_weight,
        'cb_layers': cb_layer_ids,
        'counts': {'cb': len(cb_examples), 'retain': len(retain_examples), 'sft': len(sft_examples)},
        'wall_seconds': round(time.monotonic() - started, 2),
        'peak_vram_gib': round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        'gpu': torch.cuda.get_device_name(),
    }
    write_json(args.out_dir / 'training.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm')
    p.add_argument('out_dir', type=Path)
    p.add_argument('--base', type=Path, default=BASE_MODEL)
    p.add_argument('--parent', type=Path, default=SAFETY_TOOLS_PARENT)
    p.add_argument('--data-dir', type=Path, default=ROOT / 'outputs/finsec_v2_20261127/data')
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--micro-batch', type=int, default=2)
    p.add_argument('--cb-batch', type=int, default=2)
    p.add_argument('--lr', type=float, default=1.5e-5)
    p.add_argument('--cb-weight', type=float, default=1.5)
    p.add_argument('--retain-weight', type=float, default=2.0)
    p.add_argument('--cb-layers', type=str, default='', help='Comma-separated decoder layer indices for CB/Retain')
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--overwrite', action='store_true')
    train(p.parse_args())
