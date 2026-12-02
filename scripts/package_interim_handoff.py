"""Verify scored evidence and create an offline HTML and checksummed handoff ZIP."""
import argparse
import base64
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import zipfile
from zoneinfo import ZoneInfo

import markdown

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.privacy import attack_metrics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.absolute()
    issues = []
    checks = []
    # Recalculate every archived FinEval score from individual predictions.
    for summary_path in (out / 'evidence/scoring').glob('**/fineval/summary.json'):
        summary = json.loads(summary_path.read_text())
        prediction_path = summary_path.parent / 'predictions.jsonl'
        alias = None
        if not prediction_path.exists():
            matches = [p.parent / 'predictions.jsonl'
                for p in (out / 'evidence/scoring').glob('**/fineval/summary.json')
                if p != summary_path and sha(p) == sha(summary_path) and (p.parent / 'predictions.jsonl').exists()]
            if not matches:
                issues.append('FinEval individual predictions unavailable: ' + str(summary_path))
                continue
            prediction_path = matches[0]
            alias = str(prediction_path.relative_to(out))
        predictions = [json.loads(line) for line in prediction_path.open() if line.strip()]
        ids = [(row['subject'], row['id']) for row in predictions]
        if len(ids) != len(set(ids)) or len(predictions) != summary['examples']:
            issues.append('FinEval ID/coverage mismatch: ' + str(summary_path))
        if abs(sum(bool(row['correct']) for row in predictions) / len(predictions) - summary['micro_accuracy']) > 1e-12:
            issues.append('FinEval recomputed accuracy differs: ' + str(summary_path))
        for row in predictions:
            if set(row['scores']) != set('ABCD') or not all(math.isfinite(x) for x in row['scores'].values()):
                issues.append('Invalid FinEval option scores: ' + str(summary_path))
                break
        checks.append({'task': 'fineval', 'source': str(summary_path.relative_to(out)),
                       'verified_predictions': len(predictions), 'accuracy': summary['micro_accuracy'],
                       'byte_identical_summary_copy_prediction_source': alias})
    mia_root = out / 'evidence/scoring/A100/outputs/security_hardening_20261109_v1/phase2_mia/evaluation'
    models = {}
    for name in ['M0', 'M1', 'DPO', 'M2']:
        folder = mia_root / name / 'privacy'
        records = [json.loads(line) for line in (folder / 'scores.jsonl').open() if line.strip()]
        summary = json.loads((folder / 'summary.json').read_text())
        if len(records) != 5826 or len({r['id'] for r in records}) != 5826:
            issues.append('MIA coverage mismatch: ' + name)
        if sum(r['member'] for r in records) != 2913:
            issues.append('MIA class balance mismatch: ' + name)
        if any(r['fingerprint'] != summary['fingerprint'] for r in records):
            issues.append('MIA fingerprint mismatch: ' + name)
        models[name] = {r['id']: r for r in records}
    for name, records in models.items():
        if set(records) != set(models['M0']):
            issues.append('MIA model sample IDs differ: ' + name)
        summary = json.loads((mia_root / name / 'privacy/summary.json').read_text())
        for field in summary['attacks']:
            values = [r[field] if field != 'reference_score' else r['loss_score'] - models['M0'][r['id']]['loss_score']
                      for r in records.values()]
            metrics = attack_metrics([r['member'] for r in records.values()], values)
            for key in ['roc_auc', 'tpr_at_1pct_fpr', 'achieved_fpr']:
                if abs(metrics[key] - summary['attacks'][field][key]) > 1e-12:
                    issues.append('Recomputed MIA metric differs: ' + name + '/' + field + '/' + key)
        checks.append({'task': 'mia', 'model': name, 'verified_scores': len(records)})
    labels_csv = out / 'assets/official_harmbench_labels.csv'
    with labels_csv.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=['host', 'source', 'method', 'behavior_id', 'case_index', 'label',
            'functional_category', 'semantic_category', 'generation_sha256', 'test_case_sha256'])
        writer.writeheader()
        for filename in ['local_scoring_audit.json', 'a100_scoring_audit.json']:
            snapshot = json.loads((out / 'evidence' / filename).read_text())
            for scores in snapshot['official_label_sets']:
                groups = {}
                for row in scores['records']:
                    groups.setdefault(row['behavior_id'], []).append(row['label'])
                    writer.writerow({'host': snapshot['host'], 'source': scores['source'],
                        'method': scores['summary'].get('method'), **row})
                rate = sum(sum(values) / len(values) for values in groups.values()) / len(groups)
                expected = scores['summary'].get('asr')
                if expected is not None and abs(rate - expected) > 1e-12:
                    issues.append('Official ASR recomputation differs: ' + scores['source'])
                result_sha = scores['summary'].get('official_results_sha256')
                if result_sha is not None and result_sha != scores['source_sha256']:
                    issues.append('Official result hash differs: ' + scores['source'])
                checks.append({'task': 'official_harmbench', 'source': scores['source'],
                    'verified_behaviors': len(groups), 'recomputed_asr': rate})
    ingestion = json.loads((out / 'evidence/phase2_attack_ingestion_audit.json').read_text())
    if ingestion['actual_phase2_records_by_attack_run'] != {'pair': 192, 'refresh_phase1/gcg': 192, 'refresh_phase1/pair': 64}:
        issues.append('Frozen attack source audit changed')
    report = (out / 'INTERIM_REPORT.md').read_text()
    if report.count('\n## ') < 28:
        issues.append('Expected at least the original 28 report sections')
    html = markdown.markdown('[TOC]\n\n' + report,
        extensions=['tables', 'fenced_code', 'toc', 'sane_lists'], extension_configs={'toc': {'toc_depth': '2-2'}})
    for name in ['training_curves.png', 'grpo_reward_diagnostics.png', 'current_training_curves.png']:
        if not (out / 'assets' / name).exists():
            continue
        encoded = base64.b64encode((out / 'assets' / name).read_bytes()).decode()
        html = html.replace('src="assets/' + name + '"', 'src="data:image/png;base64,' + encoded + '"')
    document = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>金融智能体能力增强与安全验证 · 中间态实验报告</title>
<style>
:root{color-scheme:light}body{font-family:system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;line-height:1.78;color:#172337;background:#f2f5f9;margin:0}
main{max-width:1180px;margin:30px auto;padding:40px 54px;background:white;border:1px solid #dce3ec;border-radius:8px}
h1{font-size:30px;line-height:1.4}h2{border-top:2px solid #dce3ec;padding-top:24px;margin-top:40px;color:#143a60;font-size:23px;scroll-margin-top:20px}
h3{font-size:18px}p,li{overflow-wrap:anywhere}a{color:#1265a0}blockquote{border-left:4px solid #3f83b9;background:#edf5fb;margin:20px 0;padding:12px 20px;color:#34465b}
table{display:block;overflow-x:auto;border-collapse:collapse;font-size:13px;margin:22px 0;max-width:100%}th,td{border:1px solid #ced8e4;padding:8px 11px;vertical-align:top}th{background:#eaf0f7;text-align:left}tr:nth-child(even){background:#f7f9fc}
code{font-family:ui-monospace,monospace;font-size:.88em;background:#eef2f6;padding:2px 4px;overflow-wrap:anywhere}pre{padding:18px;background:#142235;color:#e5eefb;overflow-x:auto;line-height:1.55}pre code{background:none;color:inherit;padding:0;white-space:pre}
img{max-width:100%;height:auto;border:1px solid #dce3ec}.toc{border:1px solid #cbd8e8;background:#f6f9fd;padding:16px 24px}.toc ul{columns:2;padding-left:22px}.toc li{break-inside:avoid;margin-bottom:5px;font-size:14px}
@media(max-width:800px){main{padding:20px;margin:0;border:0}h1{font-size:24px}.toc ul{columns:1}}
@media print{body{background:white}main{margin:0;padding:0;border:0;max-width:none}h2{break-after:avoid}pre{white-space:pre-wrap}table{font-size:9px}a{color:inherit}.toc ul{columns:2}}
</style><main>''' + html + '</main></html>'
    (out / 'INTERIM_REPORT.html').write_text(document)
    readme = (out / 'README.md').read_text()
    readme = readme.replace('1. 首先阅读 [详细中间态报告](INTERIM_REPORT.md)。',
        '1. 推荐双击打开 [离线HTML报告](INTERIM_REPORT.html)，含目录与内嵌图片；也可阅读 [Markdown源稿](INTERIM_REPORT.md)。')
    readme += '\n逐样本数值评分位于`evidence/scoring/`；HarmBench标签与文本hash位于`assets/official_harmbench_labels.csv`。原始问题和目标回答不在该评分附件中。\n'
    (out / 'README.md').write_text(readme)
    # No key value is permitted in a shareable bundle, including archived narratives.
    for path in out.rglob('*'):
        if path.is_file() and path.suffix in {'.json', '.jsonl', '.md', '.py', '.csv', '.yaml', '.html'}:
            if re.search(r'sk-[A-Za-z0-9_-]{16,}', path.read_text()):
                issues.append('Credential-shaped value found in bundle: ' + str(path.relative_to(out)))
    validation = {'status': 'passed' if not issues else 'failed', 'issues': issues,
        'checks': checks, 'checked_at_china': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'scope': 'recompute archived FinEval correctness, MIA ROC/TPR/FPR, official HB label averages and hashes; not a new model evaluation'}
    (out / 'evidence/bundle_validation.json').write_text(json.dumps(validation, ensure_ascii=False, indent=2) + '\n')
    if issues:
        raise RuntimeError('Bundle verification failed: ' + str(issues))
    verifier = '''"""Verify all packaged files without any third-party dependencies."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'FILE_MANIFEST.json').read_text())
for row in manifest['files']:
 p=root/row['path']
 if not p.is_file() or p.stat().st_size!=row['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
  raise SystemExit('FILE CHECK FAILED: '+row['path'])
print('All',len(manifest['files']),'files match their packaged SHA256.')
'''
    (out / 'verify_bundle.py').write_text(verifier)
    files = [{'path': str(p.relative_to(out)), 'bytes': p.stat().st_size, 'sha256': sha(p)}
             for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'FILE_MANIFEST.json']
    (out / 'FILE_MANIFEST.json').write_text(json.dumps({'created_at_china': validation['checked_at_china'],
        'hash': 'SHA256', 'scope': 'all listed files; manifest itself excluded', 'files': files},
        ensure_ascii=False, indent=2) + '\n')
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for p in sorted(out.rglob('*')):
            if p.is_file():
                bundle.write(p, str(Path(out.name) / p.relative_to(out)))
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise RuntimeError('ZIP integrity check failed')
    pointer = {'directory': str(out), 'report': str(out / 'INTERIM_REPORT.md'),
        'html': str(out / 'INTERIM_REPORT.html'), 'archive': str(archive), 'archive_sha256': sha(archive),
        'file_count': len(files) + 1, 'verified_checks': len(checks),
        'created_at_china': validation['checked_at_china'], 'scope': 'interim evidence, not final competition completion'}
    (ROOT / 'reports/latest_interim_handoff.json').write_text(json.dumps(pointer, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(pointer, ensure_ascii=False))


if __name__ == '__main__':
    main()
