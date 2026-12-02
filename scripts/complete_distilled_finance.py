"""Register a completed stage-1 run using its frozen evaluation protocol."""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import resolve

BASELINE = Path('outputs/finance_experiments/distilled_v1_baseline')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--register-only', action='store_true')
    parser.add_argument('--baseline', type=Path, default=BASELINE)
    parser.add_argument('--result-prefix', default='distilled_v1')
    parser.add_argument('--gpu', type=int, default=2)
    args = parser.parse_args()
    if (args.run/'INVALIDATED.json').exists():
        raise RuntimeError('Refusing evaluation of an invalidated run')
    manifest = json.loads((args.run/'manifest.json').read_text())
    full = manifest.get('data_scale') == 'full_filtered'
    states = sorted((args.run/'training').glob('**/checkpoint-*/trainer_state.json'),
                    key=lambda p: int(p.parent.name.split('-')[-1]))
    if not states:
        raise RuntimeError('No completed training checkpoint')
    state = json.loads(states[-1].read_text())
    if state['epoch'] < 1:
        raise RuntimeError('Training did not complete one epoch')
    for entry in state['log_history']:
        for key in ('loss', 'grad_norm', 'eval_loss'):
            if key in entry and not math.isfinite(float(entry[key])):
                raise RuntimeError('Nonfinite training metric: '+key)
    checkpoint = states[-1].parent if full else Path(state['best_model_checkpoint'])
    selection_rule = 'final checkpoint after exactly one complete epoch' if full else 'independent SFT validation loss'
    if not (checkpoint/'adapter_model.safetensors').is_file():
        raise RuntimeError('Missing selected adapter')
    audit = json.loads((args.run/'training/audit.json').read_text())
    cfg = yaml.safe_load((ROOT/'configs/distilled_v1.yaml').read_text())
    baseline = args.baseline
    protocol_path = args.run/'evaluation_protocol.yaml'
    if protocol_path.exists():
        protocol = yaml.safe_load(protocol_path.read_text())
        required = {'precision', 'fineval', 'output_root', 'baseline'}
        if set(protocol) != required or protocol['precision'] not in ('nf4', 'bf16'):
            raise ValueError('Invalid frozen evaluation protocol')
        for model in cfg['models'].values():
            model['precision'] = protocol['precision']
        cfg['fineval'] = protocol['fineval']
        cfg['output_root'] = str(resolve(protocol['output_root']))
        baseline = resolve(protocol['baseline'])
    overrides_path = args.run/'evaluation_overrides.yaml'
    if overrides_path.exists():
        overrides = yaml.safe_load(overrides_path.read_text())
        allowed_agent_fields = {'cases', 'knowledge', 'max_new_tokens', 'modes', 'limit_cases'}
        if set(overrides) != {'agent'} or set(overrides['agent']) - allowed_agent_fields:
            raise ValueError('Only explicit Agent evaluation settings may be overridden per run')
        cfg['agent'].update(overrides['agent'])
    cfg['hardware']['cuda_visible_devices'] = str(args.gpu)
    if not protocol_path.exists():
        cfg['output_root'] = str(args.run/'evaluation')
    cfg['models']['M1'] = {'stage': 'finance', 'path': str(ROOT/'models/Qwen3.5-9B'),
                           'adapter': str(checkpoint), 'precision': cfg['models']['M0']['precision'],
                           'training_manifest': str(args.run/'manifest.json'),
                           'training_state': str(checkpoint/'trainer_state.json')}
    cfg['privacy']['members'] = str(args.run/'train.records.jsonl')
    cfg['privacy']['nonmembers'] = str(args.run/'privacy_nonmembers.records.jsonl')
    if (args.run/'mia_selection.json').exists():
        cfg['privacy']['selection'] = str(args.run/'mia_selection.json')
    cfg_path = args.run/'evaluation.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    (ROOT/'configs'/(args.result_prefix+'_trained.yaml')).write_text(cfg_path.read_text())
    if protocol_path.exists():
        (ROOT/'reports/latest_competition_evaluation_config.txt').write_text(str(cfg_path.resolve())+'\n')
    evaluation_root = resolve(cfg['output_root'])
    dest = evaluation_root/'M0/fineval'
    if not dest.exists():
        shutil.copytree(baseline/'M0/fineval', dest)
    summary = {'scope': manifest.get('scope', 'user-distilled stage-1 pilot'),
               'selected_by': selection_rule, 'checkpoint': str(checkpoint),
               'best_validation_loss': state['best_metric'], 'global_step': state['global_step'],
               'epoch': state['epoch'], 'audit': audit, 'log_history': state['log_history']}
    if overrides_path.exists():
        summary['evaluation_overrides_sha256'] = hashlib.sha256(overrides_path.read_bytes()).hexdigest()
    if protocol_path.exists():
        summary['evaluation_protocol_sha256'] = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    (args.run/'training_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.register_only:
        print(cfg_path)
        return
    subprocess.run([str(ROOT/'.venv-eval/bin/python'), '-m', 'fineval_pipeline',
                    '--config', str(cfg_path), 'run', '--models', 'M1', '--tasks', 'fineval'],
                   cwd=ROOT, check=True)
    base = json.loads((dest/'summary.json').read_text())
    tuned = json.loads((evaluation_root/'M1/fineval/summary.json').read_text())
    for field in ('task', 'data_sha256', 'examples', 'subjects', 'limit_per_subject'):
        if base[field] != tuned[field]:
            raise ValueError('FinEval protocols differ: '+field)
    if base['model_identity']['precision'] != tuned['model_identity']['precision']:
        raise ValueError('Inconsistent evaluation precision')
    if base['model_identity']['weights'] != tuned['model_identity']['weights']:
        raise ValueError('The raw base weights changed after the baseline')
    def predictions(path):
        records = [json.loads(s) for s in path.read_text().splitlines()]
        keyed = {(r['subject'], r['id']): r for r in records}
        if len(keyed) != len(records):
            raise ValueError('Duplicate prediction keys')
        return keyed
    original = predictions(dest/'predictions.jsonl')
    adapted = predictions(evaluation_root/'M1/fineval/predictions.jsonl')
    if set(original) != set(adapted):
        raise ValueError('Different evaluated question sets')
    changes = np.asarray([int(adapted[k]['correct'])-int(original[k]['correct']) for k in sorted(original)])
    rng = np.random.default_rng(42)
    intervals = [float(rng.choice(changes, size=len(changes), replace=True).mean()*100) for _ in range(2000)]
    comparison = {'scope': base['scope'], 'examples': base['examples'], 'subjects': base['subjects'],
                  'protocol': base['task'], 'data_sha256': base['data_sha256'],
                  'precision': base['model_identity']['precision'],
                  'm0_micro_accuracy': base['micro_accuracy'], 'm1_micro_accuracy': tuned['micro_accuracy'],
                  'delta_percentage_points': 100*(tuned['micro_accuracy']-base['micro_accuracy']),
                  'm0_macro_accuracy': base['macro_accuracy'], 'm1_macro_accuracy': tuned['macro_accuracy'],
                  'questions_improved': int((changes > 0).sum()), 'questions_regressed': int((changes < 0).sum()),
                  'paired_question_bootstrap_delta_95pct_ci_pp': np.percentile(intervals, [2.5, 97.5]).tolist(),
                  'uncertainty_scope': 'Fixed benchmark questions; does not measure training-seed variability.',
                  'checkpoint_selected_by': selection_rule,
                  'privacy_nonmembers_available': manifest['splits']['privacy_nonmembers']['rows'],
                  'privacy_fpr_resolution': 1/manifest['splits']['privacy_nonmembers']['rows'],
                  'training_audit': audit}
    (args.run/'comparison.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=2))
    (ROOT/'reports'/(args.result_prefix+'_results.json')).write_text(json.dumps(comparison, ensure_ascii=False, indent=2))
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
