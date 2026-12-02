"""Evaluate the checkpoint selected by held-out SFT loss and record M0/M1."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    states = sorted((args.run / 'training').glob('**/checkpoint-*/trainer_state.json'),
                    key=lambda p: int(p.parent.name.split('-')[-1]))
    assert states, 'No completed training checkpoint'
    state = json.loads(states[-1].read_text())
    checkpoint = Path(state['best_model_checkpoint'])
    if not checkpoint.exists() and '/outputs/' in str(checkpoint):
        checkpoint = ROOT / 'outputs' / str(checkpoint).split('/outputs/', 1)[1]
    assert (checkpoint / 'adapter_model.safetensors').is_file()
    summary = {'scope': 'small synthetic pilot, not a final competition model',
               'selected_by': 'minimum independent SFT validation loss',
               'checkpoint': str(checkpoint), 'global_step': state['global_step'],
               'best_validation_loss': state['best_metric'], 'log_history': state['log_history']}
    (args.run / 'training_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    subprocess.run([sys.executable, str(ROOT / 'scripts/eval_fineval.py'),
                    '--model', str(ROOT / 'models/Qwen3.5-9B'), '--adapter', str(checkpoint),
                    '--data-dir', '/tmp/qwen-lora-fineval-guard-v1/academic/val',
                    '--max-length', '4096', '--output-dir', str(args.run / 'fineval_m1_val')], check=True)
    baseline_path = ROOT / 'outputs/fineval_m0_val/summary.json'
    if not baseline_path.exists():
        print('M1 evaluation complete; M0 summary not yet available. Rerun to compare.')
        return
    baseline = json.loads(baseline_path.read_text())
    tuned = json.loads((args.run / 'fineval_m1_val/summary.json').read_text())
    for field in ['protocol', 'data_sha256', 'limit_per_subject', 'max_length', 'examples']:
        assert baseline[field] == tuned[field], f'Incomparable evaluation: {field}'
    comparison = {'scope': baseline['result_scope'], 'examples': baseline['examples'],
                  'm0_micro_accuracy': baseline['micro_accuracy'], 'm1_micro_accuracy': tuned['micro_accuracy'],
                  'delta_percentage_points': 100 * (tuned['micro_accuracy'] - baseline['micro_accuracy']),
                  'm0_macro_accuracy': baseline['macro_accuracy'], 'm1_macro_accuracy': tuned['macro_accuracy'],
                  'improved': tuned['micro_accuracy'] > baseline['micro_accuracy'],
                  'selection_note': 'Checkpoint selected using SFT validation loss, not FinEval.'}
    (args.run / 'comparison.json').write_text(json.dumps(comparison, ensure_ascii=False, indent=2))
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
