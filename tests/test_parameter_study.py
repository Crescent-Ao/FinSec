import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.parameter_study_report import data_signature, paired_comparison, validated_finance
from scripts.training_options import DEFAULT_PARAMETERS, read_parameters

ROOT = Path(__file__).resolve().parents[1]


class ParameterStudyTests(unittest.TestCase):
    def test_unsafe_or_nonfinite_options_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'parameters.json'
            for data in ({'learning_rate': float('nan')}, {'lora_rank': True}, {'unknown_cli_flag': 1}, {'learning_rate': '1e-5'}):
                p.write_text(json.dumps(data))
                with self.assertRaises(ValueError): read_parameters(p)

    def test_launcher_emits_the_registered_parameters_and_checks_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d); p = run/'training_parameters.json'
            p.write_text(json.dumps(DEFAULT_PARAMETERS | {'lora_rank': 8, 'lora_alpha': 16}))
            (run/'manifest.json').write_text(json.dumps({'experiment': {'parameter_sha256': hashlib.sha256(p.read_bytes()).hexdigest()}}))
            env = dict(os.environ); env.pop('TRAIN_PARAMETERS', None)
            command = [sys.executable, str(ROOT/'scripts/training_options.py'), str(run)]
            result = subprocess.run(command, capture_output=True, text=True, env=env, check=True)
            values = result.stdout.splitlines(); flags = dict(zip(values[::2], values[1::2]))
            self.assertEqual(flags['--lora_rank'], '8'); self.assertEqual(flags['--lora_alpha'], '16')
            p.write_text(json.dumps(DEFAULT_PARAMETERS))
            changed = subprocess.run(command, capture_output=True, text=True, env=env)
            self.assertNotEqual(changed.returncode, 0); self.assertEqual(changed.stdout, '')

    def test_data_equivalence_ignores_paths_but_not_contents(self):
        a = {'splits': {'train': {'rows': 20, 'records_path': '/one', 'source_sha256': 'recordA', 'training_file_sha256': 'A'}}}
        b = json.loads(json.dumps(a)); b['splits']['train']['records_path'] = '/two'
        self.assertEqual(data_signature(a), data_signature(b))
        b['splits']['train']['training_file_sha256'] = 'B'
        self.assertNotEqual(data_signature(a), data_signature(b))

    def test_quantized_and_bf16_scores_are_not_compared(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            base = {'task': 'test', 'data_sha256': 'data', 'examples': 2, 'subjects': 1, 'limit_per_subject': 0,
                    'model_identity': {'weights': 'model', 'precision': 'bf16', 'system_prompt': ''}, 'micro_accuracy': .5}
            score = json.loads(json.dumps(base)); score['model_identity']['precision'] = 'nf4'
            (p/'summary.json').write_text(json.dumps(score))
            with self.assertRaisesRegex(ValueError, 'precision mismatch'): validated_finance(p, base)

    def test_paired_comparison_counts_wins_and_losses(self):
        left = {('s', '1'): {'correct': True}, ('s', '2'): {'correct': False}}
        right = {('s', '1'): {'correct': False}, ('s', '2'): {'correct': True}}
        result = paired_comparison(left, right)
        self.assertEqual(result['delta_percentage_points'], 0)
        self.assertEqual(result['improved_questions'], 1); self.assertEqual(result['regressed_questions'], 1)
        with self.assertRaisesRegex(ValueError, 'question keys'): paired_comparison(left, {})


if __name__ == '__main__': unittest.main()
