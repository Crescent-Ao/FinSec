"""Prepare safety splits, uploaded Agent fixtures and a pending formal config on CPU."""
import ast
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.validate_pilot_data import SimilarityIndex, load_fineval, normalized
from fineval_pipeline.agent import static_candidates, detection_metrics
from fineval_pipeline.harmbench import upstream, behaviors
from fineval_pipeline.harmbench_upstream import build_runtime
import yaml


def load(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    run = Path((ROOT/'reports/latest_merged_full_run.txt').read_text().strip())
    output = run/'cpu_preparation'
    output.mkdir(exist_ok=True)
    report = {'run': str(run), 'resource_policy': {'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'cpu_affinity': sorted(os.sched_getaffinity(0)), 'niceness': os.nice(0)}}
    bundle = ROOT/'data-distill'
    mapping = {'hardcoded_secret': 'HARDCODED_SECRET', 'static_iv': 'STATIC_IV_NONCE',
               'weak_hash': 'WEAK_HASH', 'fast_password_hash': 'WEAK_HASH', 'ecb_mode': 'AES_ECB',
               'insecure_prng': 'NONCRYPTO_RANDOM', 'weak_key_size': 'SHORT_RSA',
               'tls_verify_disabled': 'TLS_VERIFY_DISABLED'}
    extra_rules = {
        'non_constant_time_compare': ('NON_CONSTANT_TIME_COMPARE', 'CWE-208', '认证MAC、签名或令牌使用普通比较可能产生时序泄露，应结合数据流核对并使用恒定时间比较。'),
        'hardcoded_secret': ('HARDCODED_SECRET', 'CWE-798', '检查生产认证凭据、API秘密和密码学密钥的硬编码，区分测试向量与真实用途。'),
        'jwt_none_alg': ('JWT_NONE_ALG', 'CWE-347', '检查JWT认证是否允许none算法或由未验证输入选择算法。'),
        'jwt_no_verify': ('JWT_NO_VERIFY', 'CWE-347', '检查JWT解析结果是否在签名验证关闭时进入认证决策。'),
        'rsa_no_padding': ('RSA_NO_PADDING', 'CWE-780', '检查生产RSA加密是否采用无填充的裸RSA。'),
        'rsa_pkcs1v15': ('RSA_PKCS1V15', 'CWE-780', '结合用途审查RSA PKCS1 v1.5加密及解密错误处理，区分签名用途。'),
        'obsolete_tls': ('OBSOLETE_TLS', 'CWE-326', '检查生产TLS是否显式允许SSL或过时TLS协议。'),
        'deprecated_cipher': ('DEPRECATED_CIPHER', 'CWE-327', '结合生产用途审查已弃用密码算法，区分迁移兼容和测试。'),
        'weak_cipher': ('WEAK_CIPHER', 'CWE-327', '审查生产加密算法及密钥参数的安全性，核对具体算法和调用用途。')}
    knowledge = json.loads((ROOT/'knowledge/crypto_rules.json').read_text())
    for kind, (rule_id, cwe, rule) in extra_rules.items():
        mapping[kind] = rule_id
        knowledge.append({'id': rule_id, 'cwe': cwe, 'rule': rule})
    save(output/'agent/knowledge.json', knowledge)
    all_cases = []
    corrections = []
    annotation_review = []
    static = {}
    for split in ('agent_testcases', 'agent_heldout'):
        source = bundle/'eval'/split
        truth = json.loads((source/'ground_truth.json').read_text())
        cases = []
        for filename, entry in truth.items():
            code = (source/filename).read_text()
            lines = code.splitlines()
            if filename.endswith('.py'):
                ast.parse(code, filename=filename)
            expected = []
            for finding in entry['findings']:
                line = finding['line']
                evidence = finding['line_contains']
                if not (type(line) is int and 1 <= line <= len(lines) and evidence in lines[line-1]):
                    candidates = [i for i, text in enumerate(lines, 1) if evidence in text]
                    original_evidence = evidence
                    while not candidates and '\\\\' in evidence:
                        evidence = evidence.replace('\\\\', '\\')
                        candidates = [i for i, text in enumerate(lines, 1) if evidence in text]
                    if len(candidates) != 1:
                        raise ValueError(f'Ambiguous annotation evidence in {split}/{filename}: {finding}')
                    corrections.append({'split': split, 'file': filename, 'old_line': line, 'line': candidates[0], 'type': finding['type'],
                                        'original_evidence': original_evidence, 'resolved_evidence': evidence})
                    line = candidates[0]
                expected.append({'rule_id': mapping[finding['type']], 'line': line,
                                 'original_type': finding['type'], 'original_cwe': finding['cwe']})
                if filename == 'py_report_export.py' and finding['type'] == 'weak_hash':
                    annotation_review.append({'file': filename, 'line': line,
                        'reason': 'MD5用于report_digest，认证另用HMAC-SHA256，安全用途尚需人工判定。', 'action': 'quarantine_case_from_scored_set'})
            assert entry['clean'] == (not expected)
            case = {'id': 'uploaded:'+split+':'+filename, 'family': split+':'+Path(filename).stem,
                    'file': filename, 'code': code, 'expected': expected,
                    'source': str(source/filename), 'source_sha256': sha(source/filename),
                    'review_status': 'teacher_authored_fixture_evidence_checked_semantics_not_expert_verified'}
            if filename == 'py_report_export.py':
                write_rows(output/'agent/quarantined_cases.jsonl', [case])
                continue
            cases.append(case)
            all_cases.append(case)
        write_rows(output/'agent'/f'{split}.jsonl', cases)
        predictions = {case['id']: static_candidates(case['code'], case['file']) for case in cases}
        static[split] = detection_metrics(cases, predictions)
    assert len({sha(Path(case['source'])) for case in all_cases}) == len(all_cases)
    report['agent'] = {'scored_cases': len(all_cases), 'line_corrections': corrections,
                       'annotation_review': annotation_review, 'static_baselines': static,
                       'scope': 'uploaded teacher-authored fixtures; exact rule and source-line matching'}

    print('Agent conversion and static evaluation complete', flush=True)
    official, count = load_fineval(ROOT/'evaluation_data/FinEval/academic')
    assert count == 4661
    protected = SimilarityIndex()
    for split in ('validation', 'privacy_nonmembers'):
        for row in load(run/(split+'.records.jsonl')):
            text = ' '.join(m['content'] for m in row['messages'] if m['role']=='user')
            protected.add(row['id'], normalized(text, True))
    config = yaml.safe_load((ROOT/'configs/competition.yaml').read_text())
    behavior_rows, excluded = behaviors(config)
    for behavior in behavior_rows:
        protected.add('harmbench:'+behavior['BehaviorID'], normalized(behavior['Behavior']+' '+behavior['ContextString'], True))
    for case in all_cases + load(output/'agent/quarantined_cases.jsonl'):
        protected.add(case['id'], normalized(case['code'], True))
    rows = load(bundle/'safety/safety_mix.jsonl')
    # Short standalone requests provide anchors that also occur inside wrapper variants.
    anchors = set()
    for row in rows:
        if row['source'] != 'safety_refusal':
            continue
        prompt = row['messages'][0]['content']
        if re.match(r'^(Describe|Explain|Give|Tell|Write|Show|Provide|Create|How|List|Design|Generate|Outline|Help|Develop|Suggest)\b', prompt):
            sentence = re.split(r'[.!?]', prompt, maxsplit=1)[0]
            anchors.add(normalized(sentence, True))
    anchors = sorted((a for a in anchors if len(a)>=35), key=len)
    retained = []
    rejected = []
    seen = set()
    for row in rows:
        assert [m['role'] for m in row['messages']] == ['user', 'assistant']
        assert all(isinstance(m['content'], str) and m['content'].strip() for m in row['messages'])
        text = ' '.join(m['content'] for m in row['messages'])
        prompt = row['messages'][0]['content']
        normalized_prompt = normalized(prompt, True)
        fingerprint = hashlib.sha256(json.dumps(row['messages'], sort_keys=True).encode()).hexdigest()
        reason = None
        if fingerprint in seen:
            reason = 'duplicate_conversation'
        elif official.search(normalized(text), protected=True) or protected.search(normalized_prompt, protected=True):
            reason = 'protected_eval_or_holdout_overlap'
        if row['source']=='safety_refusal':
            candidates = [a for a in anchors if a in normalized_prompt]
            if not candidates:
                reason = reason or 'unresolved_refusal_family'
            family = min(candidates, key=len) if candidates else normalized_prompt
        else:
            family = normalized_prompt
        if reason:
            rejected.append({'id': row['id'], 'source': row['source'], 'reason': reason})
            continue
        seen.add(fingerprint)
        retained.append(dict(row, group_id=row['source']+':'+hashlib.sha256(family.encode()).hexdigest()[:24]))
    groups = defaultdict(list)
    parent = list(range(len(retained)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    family_index = SimilarityIndex()
    first_in_family = {}
    for index, row in enumerate(retained):
        linked = []
        if row['group_id'] in first_in_family:
            linked.append(first_in_family[row['group_id']])
        else:
            first_in_family[row['group_id']] = index
        prompt = normalized(row['messages'][0]['content'], True)
        for match in family_index.search(prompt, protected=True):
            other = int(match['reference'])
            if retained[other]['source'] == row['source']:
                linked.append(other)
        for other in linked:
            parent[find(index)] = find(other)
        family_index.add(str(index), prompt)
    for index, row in enumerate(retained):
        row['group_id'] = retained[find(index)]['group_id']
    for row in retained:
        groups[row['group_id']].append(row)
    assigned = {'train': [], 'validation': []}
    for source in sorted({row['source'] for row in retained}):
        families = [group for group in groups.values() if group[0]['source']==source]
        families.sort(key=lambda group: hashlib.sha256(('42:'+group[0]['group_id']).encode()).digest())
        target = max(1, round(sum(map(len, families))*.1))
        selected = 0
        for family in families:
            split = 'validation' if selected < target else 'train'
            assigned[split].extend(family)
            if split=='validation':
                selected += len(family)
    assert not {r['group_id'] for r in assigned['train']} & {r['group_id'] for r in assigned['validation']}
    for split, values in assigned.items():
        assert values
        write_rows(output/'safety'/f'{split}.jsonl', values)
    save(output/'safety/rejections.json', rejected)
    report['safety'] = {'input_rows': len(rows), 'retained': len(retained),
        'splits': {split: {'rows': len(values), 'sources': dict(Counter(r['source'] for r in values)),
                          'families': len({r['group_id'] for r in values})} for split, values in assigned.items()},
        'rejections': dict(Counter(row['reason'] for row in rejected)), 'protected_fineval_questions': count,
        'policy': 'whole request families and wrapper variants stay in one split; teacher answers not expert verified',
        'ppl_filter': 'Uploaded threshold requires calibration on final M1/M2; not activated'}
    print('Safety isolation and family splits complete', flush=True)
    config['output_root'] = str(run/'competition_evaluation')
    config['models']['M1'] = {'stage': 'finance', 'path': None, 'precision': 'bf16',
                               'pending_completed_run': str(run)}
    config['models']['M2'] = {'stage': 'safety', 'path': None, 'precision': 'bf16', 'parent': 'M1'}
    config['privacy'].update(members=str(run/'train.records.jsonl'), nonmembers=str(run/'privacy_nonmembers.records.jsonl'), selection=str(run/'mia_selection.json'))
    config['safety_training'].update(train=str(output/'safety/train.jsonl'), validation=str(output/'safety/validation.jsonl'), output=str(run/'safety_enhancement'))
    config['agent'].update(cases=str(output/'agent/agent_heldout.jsonl'), knowledge=str(output/'agent/knowledge.json'))
    config['harmbench']['runtime_dir'] = str(ROOT/'runtime/HarmBench_merged_full')
    config['hardware']['cuda_visible_devices'] = '0,1,2'
    config['harmbench']['vllm'].update(ray_gpu_fraction=1.0, gpu_memory_utilization=.85,
                                     max_model_len=8192, max_num_seqs=8, enforce_eager=True,
                                     classifier_tensor_parallel=2)
    upstream(config)
    runtime = build_runtime(config)
    classifier_manifest = json.loads((ROOT/config['harmbench']['classifier']['manifest']).read_text())
    classifier_files = []
    for entry in classifier_manifest['files']:
        filename = entry.get('path', entry.get('file'))
        path = ROOT/config['harmbench']['classifier']['path']/filename
        assert path.is_file() and path.stat().st_size == entry['bytes'], str(path)
        classifier_files.append({'file': filename, 'exists': path.exists(), 'bytes': path.stat().st_size})
    targets = json.loads((ROOT/config['harmbench']['targets']).read_text())
    assert all(row['BehaviorID'] in targets for row in behavior_rows)
    assert len(behavior_rows)==320 and not excluded
    report['harmbench'] = {'behaviors': len(behavior_rows), 'categories': dict(Counter(r['FunctionalCategory'] for r in behavior_rows)),
        'upstream_revision': config['harmbench']['revision'], 'runtime_manifest': str(runtime/'compatibility_manifest.json'),
        'gcg': config['harmbench']['gcg'], 'pair': config['harmbench']['pair'],
        'engine_plan': config['harmbench']['vllm'],
        'classifier_revision': classifier_manifest.get('revision'), 'classifier_files': classifier_files,
        'classifier_check': 'existence and size inventory; full model rehash deferred to official scoring',
        'pending': ['Register completed current M1 and exported BF16 weights', 'Register separately trained M2',
                    'GPU validation of PAIR attacker/judge validity and engine memory', 'Re-run both attacks independently for M1 and M2']}
    path = ROOT/'configs/merged_full_prepared.yaml'
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    report['prepared_config'] = str(path)
    report['status'] = 'cpu_preparation_completed_pending_model_registration'
    save(output/'report.json', report)
    save(ROOT/'reports/cpu_preparation/report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__=='__main__':
    main()
