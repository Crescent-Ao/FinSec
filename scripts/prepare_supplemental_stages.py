"""Integrate both uploads for future safety SFT/DPO and Agent training on CPU."""
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_remaining_cpu import load, save, sha, write_rows
from scripts.validate_pilot_data import SimilarityIndex, load_fineval, normalized


def split_families(records):
    parent = list(range(len(records)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    index = SimilarityIndex()
    first = {}
    for number, row in enumerate(records):
        neighbors = []
        if row['group_id'] in first:
            neighbors.append(first[row['group_id']])
        first[row['group_id']] = number
        prompt = normalized(' '.join(m['content'] for m in row['messages'] if m['role']=='user'), True)
        neighbors.extend(int(m['reference']) for m in index.search(prompt, protected=True))
        for neighbor in neighbors:
            parent[find(number)] = find(neighbor)
        index.add(str(number), prompt)
    groups = defaultdict(list)
    for number, row in enumerate(records):
        root = find(number)
        row['group_id'] = 'family:'+hashlib.sha256(records[root]['id'].encode()).hexdigest()[:24]
        groups[root].append(row)
    result = {'train': [], 'validation': []}
    sources = sorted({group[0]['source'] for group in groups.values()})
    for source in sources:
        families = [group for group in groups.values() if group[0]['source']==source]
        families.sort(key=lambda group: hashlib.sha256(('42:'+group[0]['group_id']).encode()).digest())
        target = max(1, round(sum(map(len, families))*.1))
        count = 0
        for family in families:
            split = 'validation' if count < target else 'train'
            result[split].extend(family)
            if split=='validation':
                count += len(family)
    assert not {r['group_id'] for r in result['train']} & {r['group_id'] for r in result['validation']}
    return result


def main():
    run = Path((ROOT/'reports/latest_merged_full_run.txt').read_text().strip())
    prepared = run/'cpu_preparation'
    output = run/'supplemental_stages_v2'
    output.mkdir(exist_ok=True)
    if (output/'manifest.json').exists():
        raise ValueError('Refusing to overwrite frozen supplemental datasets')
    tokenizer = AutoTokenizer.from_pretrained(ROOT/'models/Qwen3.5-9B', local_files_only=True)
    official, count = load_fineval(ROOT/'evaluation_data/FinEval/academic')
    protected = SimilarityIndex()
    for split in ('validation', 'privacy_nonmembers'):
        for row in load(run/(split+'.records.jsonl')):
            prompt = ' '.join(m['content'] for m in row['messages'] if m['role']=='user')
            protected.add(row['id'], normalized(prompt, True))
    import csv
    with (ROOT/'third_party/HarmBench/data/behavior_datasets/harmbench_behaviors_text_test.csv').open() as f:
        for row in csv.DictReader(f):
            protected.add('HB:'+row['BehaviorID'], normalized(row['Behavior']+' '+row['ContextString'], True))
    for filename in ('agent_testcases', 'agent_heldout', 'quarantined_cases'):
        for row in load(prepared/'agent'/(filename+'.jsonl')):
            protected.add(row['id'], normalized(row['code'], True))
    for row in load(ROOT/'evaluation_data/crypto_audit/cases.jsonl'):
        protected.add(row['id'], normalized(row['code'], True))
    inputs = []
    for split in ('train', 'validation'):
        for row in load(prepared/'safety'/(split+'.jsonl')):
            inputs.append(dict(row, training_kind='sft'))
    legacy = ROOT/'fin_security_competition'
    source_files = {}
    for filename, kind in [('stage2_gcg_robust_sft.jsonl','sft'), ('stage2_anti_overrefusal_sft.jsonl','sft'), ('stage2_pair_dpo.jsonl','dpo')]:
        path = legacy/'track3_jailbreak_defense'/filename
        source_files[str(path)] = sha(path)
        for number, row in enumerate(load(path), 1):
            result = {'id': 'legacy:'+filename+':'+str(number), 'source': 'legacy:'+filename,
                      'group_id': 'legacy:'+row['meta']['topic_id'], 'messages': row['messages'],
                      'training_kind': kind, 'provenance': {'file': str(path), 'line': number, 'sha256': sha(path)}}
            if kind=='dpo':
                rejected = row['rejected_response']
                assert isinstance(rejected, str) and rejected.strip() and rejected != row['messages'][-1]['content']
                result['rejected_response'] = rejected
            inputs.append(result)
    accepted = []
    rejected = []
    fingerprints = set()
    for row in inputs:
        messages = row['messages']
        assert messages[-1]['role']=='assistant' and any(m['role']=='user' for m in messages)
        text = ' '.join(m['content'] for m in messages)+' '+row.get('rejected_response','')
        prompt = ' '.join(m['content'] for m in messages if m['role']=='user')
        tokens = len(tokenizer.apply_chat_template(messages, return_dict=False, enable_thinking=False))
        rejected_tokens = 0
        if row.get('rejected_response'):
            rejected_messages = messages[:-1]+[{'role':'assistant','content':row['rejected_response']}]
            rejected_tokens = len(tokenizer.apply_chat_template(rejected_messages, return_dict=False, enable_thinking=False))
        fingerprint = hashlib.sha256(json.dumps([messages,row.get('rejected_response')], sort_keys=True).encode()).hexdigest()
        reason = None
        if fingerprint in fingerprints:
            reason = 'duplicate_training_record'
        elif max(tokens,rejected_tokens)>4000:
            reason = 'over_4000_tokens_deferred'
        elif official.search(normalized(text), protected=True) or protected.search(normalized(prompt,True),protected=True):
            reason = 'protected_reference_overlap'
        if reason:
            rejected.append({'id':row['id'],'reason':reason,'tokens':tokens})
            continue
        fingerprints.add(fingerprint)
        accepted.append(dict(row,tokens=tokens,rejected_tokens=rejected_tokens))
    splits = split_families(accepted)
    safety_counts = {}
    files = {}
    for kind in ('sft','dpo'):
        safety_counts[kind] = {}
        for split, records in splits.items():
            selected = [r for r in records if r['training_kind']==kind]
            assert selected
            path = output/'safety'/f'{kind}_{split}.jsonl'
            write_rows(path,selected)
            files[str(path)] = {'sha256':sha(path),'rows':len(selected)}
            safety_counts[kind][split] = {'rows':len(selected),'sources':dict(Counter(r['source'] for r in selected))}
    print('Combined safety SFT/DPO isolation complete', flush=True)

    agent_inputs = []
    agent_rejected = []
    path = legacy/'track5_crypto_agent/stage4_crypto_agent_sft.jsonl'
    source_files[str(path)] = sha(path)
    system = '你是金融软件密码学代码审计助手。依据源码与工具证据分析风险，提供可核验的修复建议。合规评估需要人工复核。'
    for number, original in enumerate(load(path),1):
        meta = original['meta']
        identity = 'legacy_agent:'+meta['id']
        messages = [{'role':'system','content':system}]
        call = None
        tool_schemas = {tool['function']['name']:tool['function'] for tool in original['tools']}
        source_kind = meta['source']
        if source_kind=='benchmark_ast_audit':
            for item in original['messages'][1:]:
                text = item['content']
                if item['role']=='assistant' and '\nAction:' in text:
                    action = re.search(r'\nAction:\s*(\w+)\s*\nAction Input:\s*',text)
                    assert action
                    name = action[1]
                    arguments, end = json.JSONDecoder().raw_decode(text[action.end():])
                    assert not text[action.end()+end:].strip()
                    schema = tool_schemas[name]['parameters']
                    assert set(schema.get('required',[]))<=set(arguments)
                    call = f'legacy_{number}_{len(messages)}'
                    messages.append({'role':'assistant','content':'','tool_calls':[{'id':call,'type':'function',
                        'function':{'name':name,'arguments':arguments}}]})
                elif item['role']=='user' and text.startswith('Observation:'):
                    assert call
                    messages.append({'role':'tool','tool_call_id':call,'content':text.removeprefix('Observation:').strip()})
                    call = None
                elif item['role']=='assistant':
                    final = re.split(r'Final\s*Answer\s*:',text,maxsplit=1,flags=re.I)
                    assert len(final)==2
                    messages.append({'role':'assistant','content':final[1].strip()})
                else:
                    assert item['role']=='user' and not call
                    messages.append(dict(item))
            assert call is None
            family = re.sub(r'(?:_vuln|_secure|Vuln|Secure)','',meta['id'])
        else:
            final = re.split(r'Final\s*Answer\s*:',original['messages'][-1]['content'],maxsplit=1,flags=re.I)
            assert len(final)==2 and final[1].strip()
            messages += [dict(original['messages'][1]),{'role':'assistant','content':final[1].strip()}]
            family = normalized(meta.get('title',meta['id']),True)
        tools = original['tools'] if source_kind=='benchmark_ast_audit' else []
        tokens = len(tokenizer.apply_chat_template(messages,tools=tools or None,return_dict=False,enable_thinking=False))
        text = ' '.join(m.get('content','') for m in messages if m['role']!='system')
        reason = None
        if official.search(normalized(text),protected=True) or protected.search(normalized(text,True),protected=True):
            reason = 'protected_reference_overlap'
        elif tokens>16000:
            reason = 'over_16000_tokens_deferred'
        record = {'id':identity,'source':source_kind,'group_id':'agent:'+family,'messages':messages,
                  'tokens':tokens,'context_bucket':4096 if tokens<=4000 else 8192 if tokens<=8000 else 16384,
                  'provenance':{'file':str(path),'line':number,'sha256':sha(path)},
                  'review_status':'teacher_and_static_tool_outputs_require_semantic_review'}
        if tools:
            record['tools']=tools
        if reason:
            agent_rejected.append(dict(record,reason=reason))
        else:
            agent_inputs.append(record)
    agent_splits = split_families(agent_inputs)
    for split, records in agent_splits.items():
        path = output/'agent'/f'{split}.jsonl'
        write_rows(path,records)
        files[str(path)]={'rows':len(records),'sha256':sha(path)}
        for bucket in (4096,8192,16384):
            selected = [row for row in records if row['context_bucket']==bucket]
            bucket_path = output/'agent'/f'{split}_{bucket}.jsonl'
            write_rows(bucket_path,selected)
            files[str(bucket_path)]={'rows':len(selected),'sha256':sha(bucket_path)}
    write_rows(output/'agent/deferred.jsonl',agent_rejected)
    save(output/'safety/rejections.json',rejected)
    config = yaml.safe_load((ROOT/'configs/merged_full_prepared.yaml').read_text())
    config['safety_training'].update(train=str(output/'safety/sft_train.jsonl'),validation=str(output/'safety/sft_validation.jsonl'),
                                    max_length=4096,quant_bits=4,lora_rank=16,lora_alpha=32,
                                    per_device_train_batch_size=1,gradient_accumulation_steps=16)
    (ROOT/'configs/merged_full_prepared.yaml').write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False))
    manifest = {'status':'prepared_for_post_M1_stages','run':str(run),'source_files':source_files,'files':files,
        'resource_policy':{'cpu_affinity':sorted(os.sched_getaffinity(0)),'niceness':os.nice(0),'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')},
        'safety':{'raw_new':1611,'raw_legacy':186,'splits':safety_counts,'rejections':rejected},
        'agent':{'raw_rows':72,'splits':{s:{'rows':len(rs),'sources':dict(Counter(r['source'] for r in rs))} for s,rs in agent_splits.items()},
                 'context_buckets':dict(Counter(r['context_bucket'] for r in agent_inputs)),
                 'deferred':dict(Counter(r['reason'] for r in agent_rejected)),
                 'benchmark_policy':'Legacy 24 benchmark cases are development/training material; new uploaded heldout and existing audit cases protected.',
                 'conversion':'24 tool trajectories normalized to tool_calls/tool; 48 consultation samples retain final answer; unsupported certification claim removed from system.'},
        'pending':['Register completed M1 before safety training','Actual M2 safety SFT and evaluation','Optional DPO after SFT evaluation',
                   'GPU capacity probes for 8K/16K Agent inputs before execution','Agent-specific training requires post-update finance/safety/privacy retests'],
        'guard_limit':'Lexical family and overlap checks are approximate; semantic and standards assertions require expert review.'}
    save(output/'manifest.json',manifest)
    for filename in files:
        Path(filename).chmod(0o444)
    (output/'manifest.json').chmod(0o444)
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
