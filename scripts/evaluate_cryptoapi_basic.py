"""External file-level transfer check on the pinned CryptoAPI-Bench basic section."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline import candidate_audit as audit
from fineval_pipeline.core import Backend, append, bind, digest, model_identity, rows, write_json

REVISION = 'e6b6b50fef6970151300c1ac2de62e188ba6de19'
TOKEN = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|//[^\n]*|/\*[\s\S]*?\*/|[A-Za-z_$][A-Za-z0-9_$]*''')


def prepare(checkout, out):
    import openpyxl
    actual = subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(checkout), 'status', '--porcelain'], text=True)
    if actual != REVISION or dirty:
        raise ValueError('Expected clean pinned upstream checkout')
    workbook = checkout / 'CryptoAPI-Bench_details.xlsx'
    files = {p.stem.lower(): p for p in checkout.glob('src/main/java/**/*.java')}
    sheet = openpyxl.load_workbook(workbook, read_only=True, data_only=True).active
    section = None
    cases, missing = [], []
    for props, filename, _, positive, *_ in sheet.values:
        if props:
            section = props
        if section != 'Basis benchmark' or type(positive) is not bool:
            continue
        path = files.get(Path(filename.strip()).stem.lower())
        if path is None:
            missing.append(filename)
            continue
        code = path.read_text()
        # Hide benchmark labels encoded in package paths, comments and class names.
        code = re.sub(r'^\s*package\s+[\w.]+\s*;', '', code, flags=re.M)
        def neutral(match):
            word = match.group()
            if word.startswith(('//', '/*')):
                return ' ' + '\n' * word.count('\n')
            return 'ReviewedClass' if word.lower() in files else word
        case_id = digest(path)
        cases.append({'id': case_id, 'upstream': str(path.relative_to(checkout)), 'positive': positive,
                      'source': TOKEN.sub(neutral, code)})
    if len(cases) + len(missing) != 46 or len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Unexpected workbook coverage')
    out.mkdir(parents=True, exist_ok=False)
    data = out / 'cases.jsonl'
    data.write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in cases))
    (out / 'LICENSE').write_bytes((checkout / 'LICENSE').read_bytes())
    write_json(out / 'manifest.json', {'revision': actual, 'project': 'https://github.com/CryptoAPI-Bench/CryptoAPI-Bench',
        'workbook_sha256': digest(workbook), 'data_sha256': digest(data), 'missing_source': missing,
        'cases': len(cases), 'positive': sum(c['positive'] for c in cases),
        'scope': 'All resolvable basic-section files. Any reported finding vs upstream file-level binary label; '
                 'rule and line accuracy are not measured. Public benchmark may have appeared in pretraining.'})


def score(data_dir, output, adapter):
    manifest = json.loads((data_dir/'manifest.json').read_text())
    data = data_dir/'cases.jsonl'
    if manifest['revision'] != REVISION or digest(data) != manifest['data_sha256']:
        raise ValueError('External evaluation data changed')
    cases = rows(data)
    spec = {'path': str(audit.BASE), 'adapter': str(adapter), 'precision': 'nf4'}
    identity = model_identity(spec)
    run_id = bind(output, {'protocol': 'cryptoapi-basic-file-binary-v1', 'data': digest(data), 'model': identity,
                           'review_code': digest(audit.__file__), 'rules': digest(audit.KNOWLEDGE),
                           'evaluator': digest(__file__)})
    prediction_path = output / 'predictions.jsonl'
    cached = rows(prediction_path) if prediction_path.is_file() else []
    results = {r['id']: r for r in cached}
    if (len(results) != len(cached) or not results.keys() <= {c['id'] for c in cases} or
            any(r['fingerprint'] != run_id for r in cached)):
        raise ValueError('Invalid saved external predictions')
    backend, rules = Backend(spec), audit.load_rules()
    for c in cases:
        if c['id'] not in results:
            answer = audit.review(c['source'], 'Source.java', rules, backend)
            record = dict(answer, id=c['id'], fingerprint=run_id)
            append(prediction_path, record)
            results[c['id']] = record
    tp = fp = tn = fn = 0
    for c in cases:
        predicted = bool(results[c['id']]['findings'])
        tp += int(predicted and c['positive'])
        fp += int(predicted and not c['positive'])
        tn += int(not predicted and not c['positive'])
        fn += int(not predicted and c['positive'])
    summary = dict(model=identity, tp=tp, fp=fp, tn=tn, fn=fn, cases=len(cases), accuracy=(tp+tn)/len(cases),
                   precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn),
                   external_model_calls=0, fingerprint=run_id)
    write_json(output/'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('prepare')
    build.add_argument('checkout', type=Path)
    build.add_argument('data', type=Path)
    test = commands.add_parser('score')
    test.add_argument('data', type=Path)
    test.add_argument('output', type=Path)
    test.add_argument('--adapter', type=Path, default=audit.FINSEC)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.checkout, args.data)
    else:
        score(args.data, args.output, args.adapter)
