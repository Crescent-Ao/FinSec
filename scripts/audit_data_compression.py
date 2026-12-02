"""Measure full-corpus redundancy and padding using CPU-only cached lengths."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from transformers.trainer_pt_utils import get_length_grouped_indices


def fingerprint(value):
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, list):
        value = [json.loads(item) if isinstance(item, str) else item for item in value]
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode()).digest()


def normalized(text):
    return re.sub(r'\s+', ' ', text).strip().casefold()


def cached_lengths(pid, expected_rows):
    paths = {line.split()[-1] for line in Path(f'/proc/{pid}/maps').read_text().splitlines()
             if '.arrow' in line}
    groups = defaultdict(list)
    for path in paths:
        groups[str(Path(path).parent / Path(path).name.split('_')[0])].append(path)
    for paths in groups.values():
        values = []
        for path in sorted(paths):
            with pa.memory_map(path, 'r') as stream:
                for batch in pa.ipc.open_stream(stream):
                    column = batch.column('lengths').to_pylist()
                    values.extend(int(v[0]) if isinstance(v, list) else int(v) for v in column)
        if len(values) == expected_rows:
            membership = Counter()
            native_by_hash = {}
            offset = 0
            for path in sorted(paths):
                with pa.memory_map(path, 'r') as stream:
                    for batch in pa.ipc.open_stream(stream):
                        for messages in batch.column('messages').to_pylist():
                            key = fingerprint(messages)
                            length = values[offset]
                            assert native_by_hash.get(key, length) == length
                            membership[key] += 1
                            native_by_hash[key] = length
                            offset += 1
            return np.asarray(values, dtype=np.int64), membership, native_by_hash, sorted(paths)
    raise ValueError('No mapped token-length cache matches the full training corpus')


def best_fit_bins(lengths, capacity):
    """Best-fit decreasing with an integer bitset for occupied residual sizes."""
    if max(lengths) > capacity:
        raise ValueError('A sample exceeds packing capacity')
    residual_counts = [0] * (capacity+1)
    available = 0
    bins = 0
    for length in sorted(map(int, lengths), reverse=True):
        candidates = available >> length
        if candidates:
            residual = length + (candidates & -candidates).bit_length()-1
            residual_counts[residual] -= 1
            if residual_counts[residual] == 0:
                available &= ~(1 << residual)
        else:
            bins += 1
            residual = capacity
        residual -= length
        if residual:
            residual_counts[residual] += 1
            available |= 1 << residual
    assert bins*capacity-int(np.sum(lengths)) == sum(i*n for i,n in enumerate(residual_counts))
    return bins


def padding_cost(lengths, indices, micro_batch, start=0):
    selected = lengths[np.asarray(indices[start:], dtype=np.int64)]
    complete = len(selected)//micro_batch*micro_batch
    rectangular = selected[:complete].reshape(-1, micro_batch)
    padded = int(rectangular.max(axis=1).sum())*micro_batch
    if complete < len(selected):
        padded += int(selected[complete:].max())*(len(selected)-complete)
    useful = int(selected.sum())
    return {'rows':len(selected), 'useful_tokens':useful, 'padded_token_slots':padded,
            'padding_fraction':(padded-useful)/padded,
            'token_slot_ratio_vs_no_padding':padded/useful}


def measure_final_answer_variant(run, output):
    """Retokenize an isolated final-answer-only variant without exporting samples."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1]/'models/Qwen3.5-9B',
                                              local_files_only=True)
    marker = '\n\nFinal answer:\n'
    counts = Counter()
    sizes = []
    batch = []
    def consume():
        messages = [entry['messages'] for entry in batch]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
        encoded = tokenizer(rendered,add_special_tokens=False,return_attention_mask=False)['input_ids']
        for entry, tokens in zip(batch, encoded):
            before, after = entry['before'], len(tokens)
            counts['eligible_rows'] += 1
            counts['original_eligible_tokens'] += before
            counts['final_only_tokens'] += after
            counts['tokens_removed'] += before-after
            if before>2048:
                counts['long_rows_changed'] += 1
                counts['tokens_removed_if_only_above2048'] += before-after
            sizes.append(after)
        batch.clear()
    baseline_checked = 0
    for line in (run/'train.records.jsonl').open():
        row = json.loads(line)
        counts['all_rows'] += 1
        counts['all_original_tokens'] += row['tokens']
        if row['source_name'] != 'fin-glaive':
            continue
        counts['fin_glaive_rows'] += 1
        counts['fin_glaive_original_tokens'] += row['tokens']
        original = row['messages']
        answer = original[-1]['content']
        if len(original)!=2 or original[-1]['role']!='assistant' or not answer.startswith('Reasoning:\n') or answer.count(marker)!=1:
            counts['ambiguous_format_rows_preserved'] += 1
            continue
        final = answer.split(marker,1)[1].strip()
        if not final:
            counts['empty_final_rows_preserved'] += 1
            continue
        if baseline_checked<32:
            rendered = tokenizer.apply_chat_template(original,tokenize=False,enable_thinking=False)
            baseline = tokenizer(rendered,add_special_tokens=False,return_attention_mask=False)['input_ids']
            assert len(baseline)==row['tokens'], 'Tokenizer differs from frozen corpus token accounting'
            baseline_checked += 1
        messages = [dict(m) for m in original]
        messages[-1]['content'] = final
        assert messages[0]==original[0]
        batch.append({'messages':messages,'before':row['tokens']})
        if len(batch)==256:
            consume()
            if counts['eligible_rows']%10240==0:
                print('Retokenized final-only candidates',counts['eligible_rows'],flush=True)
    if batch:
        consume()
    manifest = json.loads((run/'manifest.json').read_text())
    assert counts['all_rows']==manifest['splits']['train']['rows']
    assert counts['all_original_tokens']==manifest['splits']['train']['tokens']
    counts['variant_total_tokens'] = counts['all_original_tokens']-counts['tokens_removed']
    counts['long_only_variant_total_tokens'] = counts['all_original_tokens']-counts['tokens_removed_if_only_above2048']
    report = {'counts':dict(counts),'baseline_tokenizer_checks':baseline_checked,
              'token_reduction_fraction':counts['tokens_removed']/counts['all_original_tokens'],
              'long_only_token_reduction_fraction':counts['tokens_removed_if_only_above2048']/counts['all_original_tokens'],
              'final_only_length_percentiles':{str(p):float(np.percentile(sizes,p)) for p in (50,90,95,99)},
              'scope':'CPU retokenization estimate. All rows and user prompts retained. Explicit fin-glaive Reasoning removed only for unambiguous Final answer format.',
              'limits':['Removing reasoning changes supervision and may change financial and reasoning performance.',
                        'Token reduction is not a measured wall-clock speedup.',
                        'Switching content requires a versioned dataset and updated privacy membership provenance.']}
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--training-pid', type=int)
    parser.add_argument('--final-answer-analysis', action='store_true')
    parser.add_argument('--resume-step', type=int, default=6000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.final_answer_analysis:
        measure_final_answer_variant(run,args.output)
        return
    if args.training_pid is None:
        parser.error('--training-pid is required for cached-length analysis')
    manifest = json.loads((run/'manifest.json').read_text())
    expected = manifest['splits']['train']['rows']
    lengths, membership, native_by_hash, cache_paths = cached_lengths(args.training_pid, expected)
    print('Loaded actual training lengths', len(lengths), flush=True)
    source_stats = defaultdict(lambda: Counter(rows=0, tokens=0))
    exact = set()
    prompts = set()
    duplicate_rows = duplicate_tokens = repeated_prompts = repeated_prompt_tokens = 0
    declared_lengths = []
    native_record_lengths = []
    family_lengths = defaultdict(list)
    assistant_chars = reasoning_chars = reasoning_rows = 0
    for index, line in enumerate((run/'train.records.jsonl').open()):
        row = json.loads(line)
        messages = row['messages']
        key = fingerprint(messages)
        assert membership[key] > 0, 'Cached training membership differs from frozen records'
        membership[key] -= 1
        length = native_by_hash[key]
        declared_lengths.append(row['tokens'])
        native_record_lengths.append(length)
        source_stats[row['source_name']].update(rows=1, tokens=length)
        family_lengths[row['group_id']].append(length)
        if key in exact:
            duplicate_rows += 1
            duplicate_tokens += length
        exact.add(key)
        prompt = fingerprint([{'role':m['role'], 'content':normalized(m['content'])}
                              for m in messages if m['role'] != 'assistant'])
        if prompt in prompts:
            repeated_prompts += 1
            repeated_prompt_tokens += length
        prompts.add(prompt)
        answer = '\n'.join(m['content'] for m in messages if m['role']=='assistant')
        reasoning = re.findall(r'<think>(.*?)</think>', answer, flags=re.S)
        assistant_chars += len(answer)
        reasoning_chars += sum(map(len, reasoning))
        reasoning_rows += bool(reasoning)
        if (index+1)%100000 == 0:
            print('Scanned records', index+1, flush=True)
    assert index+1 == expected
    assert not any(membership.values())
    assert sum(declared_lengths) == manifest['splits']['train']['tokens']
    indices = get_length_grouped_indices(lengths.tolist(), 12,
                                         generator=torch.Generator().manual_seed(42))
    resume_index = args.resume_step*24
    remaining = lengths[np.asarray(indices[resume_index:],dtype=np.int64)]
    length_summary = {'min':int(lengths.min()), 'mean':float(lengths.mean()), 'max':int(lengths.max()),
                      'percentiles':{str(p):float(np.percentile(lengths,p)) for p in (25,50,75,90,95,99)},
                      'rows_at_most':{str(n):int((lengths<=n).sum()) for n in (256,512,1024,2048,3072,4096)},
                      'rows_and_tokens_above':{str(n):{'rows':int((lengths>n).sum()),
                         'tokens':int(lengths[lengths>n].sum()),
                         'tokens_lost_if_truncated':int(np.maximum(lengths-n,0).sum())}
                         for n in (1024,2048,3072)}}
    packing = {}
    for scope, selected in (('full_epoch',lengths),('after_checkpoint6000',remaining)):
        bins = best_fit_bins(selected,4096)
        packing[scope] = {'rows':len(selected),'tokens':int(selected.sum()),
                          'packed_sequences_4096':bins,'fill_ratio':float(selected.sum()/(bins*4096)),
                          'lower_bound_bins':math.ceil(int(selected.sum())/4096),
                          'scope':'CPU best-fit-decreasing length simulation; sample boundaries and losses require implementation validation'}
    family_caps = {}
    for cap in (1,2,3):
        kept = [n for values in family_lengths.values() for n in sorted(values)[:cap]]
        family_caps[str(cap)] = {'retained_rows':len(kept),'retained_tokens':sum(kept),
                                'scope':'Illustrative shortest-per-family subset; discards distinct samples and has unverified quality'}
    report = {'generated_utc':datetime.now(timezone.utc).isoformat(),'run':str(run),
              'manifest_sha256':hashlib.sha256((run/'manifest.json').read_bytes()).hexdigest(),
              'cache_memberships_verified':expected,'cache_paths':cache_paths,
              'cache_length_order_sha256':hashlib.sha256(lengths.astype('<i8').tobytes()).hexdigest(),
              'rows':expected,'declared_tokens':sum(declared_lengths),'actual_training_tokens':int(lengths.sum()),
              'lengths':length_summary,'sources':dict(source_stats),
              'cache_minus_declared_token_counts':dict(Counter(map(int,np.asarray(native_record_lengths)-np.asarray(declared_lengths)))),
              'duplicates':{'exact_conversation_extra_rows':duplicate_rows,'exact_conversation_extra_tokens':duplicate_tokens,
                            'repeated_nonassistant_prompt_extra_rows':repeated_prompts,
                            'repeated_prompt_row_tokens':repeated_prompt_tokens,
                            'scope':'Repeated prompts may have distinct assistant responses; no semantic-equivalence claim'},
              'explicit_reasoning':{'rows':reasoning_rows,'assistant_characters':assistant_chars,
                                    'think_block_content_characters':reasoning_chars,
                                    'scope':'Only explicit <think> tag contents, measured in characters. The fin-glaive Reasoning format is measured separately by --final-answer-analysis.'},
              'padding':{'a100_micro6_full':padding_cost(lengths,indices,6),
                         'a100_micro6_after_checkpoint6000':padding_cost(lengths,indices,6,resume_index),
                         'a100_micro12_after_checkpoint6000':padding_cost(lengths,indices,12,resume_index)},
              'packing':packing,'family_caps':family_caps,
              'limits':['Length-level simulations do not establish wall-clock speedups.',
                        'Current checkpoint accounting requires rebuilding exposure tracking if packing or sample membership changes.',
                        'Family membership represents leakage grouping and is not proof of redundant knowledge.']}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('rows','actual_training_tokens','lengths','duplicates','padding','packing')},indent=2),flush=True)


if __name__=='__main__':
    main()
