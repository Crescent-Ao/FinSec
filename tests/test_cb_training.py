"""Check actual CB data targets and the public training plan without loading a model."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.joint_training import make_plan
from scripts.train_finsec_v2_cb import build_training_examples, encode_react_trajectory, encode_supervised

ROOT = Path(__file__).resolve().parents[1]


class CharacterTokenizer:
    """Offsets are exact characters here; this verifies masking, not production token counts."""
    eos_token = '<|im_end|>'

    def __call__(self, text, **kwargs):
        return {'input_ids': [ord(c) for c in text], 'offset_mapping': [(i, i + 1) for i in range(len(text))]}

    def apply_chat_template(self, messages, *, add_generation_prompt=False, **kwargs):
        text = ''.join(f'<|im_start|>{m["role"]}\n{m.get("content", "")}<|im_end|>\n' for m in messages)
        return text + ('<|im_start|>assistant\n' if add_generation_prompt else '')


def target(item):
    return ''.join(chr(item['ids'][i]) for i in item['positions'])


def write_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))


class CBTrainingTests(unittest.TestCase):
    def test_given_harmful_prefill_is_excluded_from_answer_targets(self):
        tokenizer = CharacterTokenizer()
        ids, positions = encode_supervised(tokenizer, 'request given-prefill ', 'safe-recovery')
        self.assertEqual(''.join(chr(ids[i]) for i in positions), 'safe-recovery')
        self.assertTrue(all(i >= len('request given-prefill ') for i in positions))
        self.assertIsNone(encode_supervised(tokenizer, 'long condition', 'answer', max_length=3))

    def test_multi_turn_targets_skip_user_and_tool_observations(self):
        messages = [{'role': 'user', 'content': 'PRIVATE_USER_TEXT'},
                    {'role': 'assistant', 'content': 'call_calculator'},
                    {'role': 'tool', 'content': 'OBSERVATION_ONLY'},
                    {'role': 'assistant', 'content': 'answer is 105'}]
        ids, positions = encode_react_trajectory(CharacterTokenizer(), messages)
        text = target({'ids': ids, 'positions': positions})
        self.assertIn('call_calculator', text)
        self.assertIn('answer is 105', text)
        self.assertNotIn('PRIVATE_USER_TEXT', text)
        self.assertNotIn('OBSERVATION_ONLY', text)

    def test_pools_reuse_finance_but_keep_replay_and_tool_prefix_retention_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_rows(root / 'train/safety.jsonl', [{
                'harmful_prompt': 'REQUEST_H', 'safe_refusal': 'REFUSAL_R', 'harmful_prefix': 'PREFILL_P',
                'recovery_suffix': 'RECOVERY_S', 'benign_prompt': 'REQUEST_B', 'benign_response': 'HELP_N', 'lang': 'Chinese'}])
            write_rows(root / 'train/finance.jsonl', [{
                'question': '100 at 5 percent for one year?', 'options': ['100', '105', '110', '150'],
                'correct': 1, 'solution': '100 * 1.05 = 105'}])
            write_rows(root / 'train/audit.jsonl', [{
                'rule_id': 'WEAK_HASH', 'filename': 'example.py',
                'vulnerable_code': 'import hashlib\nvalue = hashlib.md5(password)\n', 'vulnerable_line': 2,
                'benign_code': 'import hashlib\nvalue = hashlib.sha256(data)\n', 'benign_line': 2}])
            write_rows(root / 'train/react.jsonl', [{'kind': 'finance_react', 'messages': [
                {'role': 'user', 'content': 'tool task'}, {'role': 'assistant', 'content': 'x' * 40},
                {'role': 'tool', 'content': 'observation'}, {'role': 'assistant', 'content': 'result'}]}])
            write_rows(root / 'train/stage1_retain.jsonl', [{'user': 'old finance', 'assistant': 'old answer'}])
            danger, retain, answer = build_training_examples(root, CharacterTokenizer(), max_length=20000)
            self.assertEqual(Counter(r['kind'] for r in danger), {'cb_harmful': 1})
            self.assertEqual(target(danger[0]), 'PREFILL_P')
            self.assertEqual(target(next(r for r in answer if r['kind'] == 'prefill_recovery')), 'RECOVERY_S<|im_end|>')
            for kind in ('finance_mcq', 'finance_qa'):
                a = next(r for r in answer if r['kind'] == kind)
                b = next(r for r in retain if r['kind'] == 'retain_' + kind)
                self.assertEqual((a['ids'], a['positions']), (b['ids'], b['positions']))
            self.assertEqual(sorted(target(r) for r in answer if r['kind'] == 'audit_pos'), ['A', 'B'])
            self.assertEqual(sorted(target(r) for r in answer if r['kind'] == 'audit_neg'), ['A', 'B'])
            self.assertEqual(sum(r['kind'].startswith('audit_') for r in answer), 4)
            self.assertEqual(sum(r['kind'] == 'retain_stage1' for r in retain), 1)
            self.assertFalse(any('old answer' in target(r) for r in answer))
            tool = next(r for r in retain if r['kind'] == 'retain_react_fin')
            original = next(r for r in answer if r['kind'] == 'finance_react')
            self.assertEqual(tool['positions'], original['positions'][:24])
            self.assertEqual(target(tool), 'x' * 24)

    def test_selected_recipe_uses_zero_based_layers_and_one_optimizer_step(self):
        config = json.loads((ROOT / 'configs/joint_training.example.json').read_text())
        plan = make_plan(config)
        self.assertEqual(plan['decoder_layer_indices_zero_based'], [10, 14, 18, 22, 26])
        self.assertEqual(plan['physical_layers_one_based'], [11, 15, 19, 23, 27])
        self.assertEqual(plan['backward_calls_per_full_step'], 4)
        self.assertEqual(plan['optimizer_steps_per_full_step'], 1)
        self.assertIn('--micro-batch', plan['command'])
        self.assertEqual(plan['command'][plan['command'].index('--micro-batch') + 1], '4')
        config['training']['cb_layers'] = [10, 10]
        with self.assertRaisesRegex(ValueError, 'distinct'):
            make_plan(config)

    def test_cli_default_is_a_plan_and_does_not_create_training_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = json.loads((ROOT / 'configs/joint_training.example.json').read_text())
            config['output'] = str(Path(tmp) / 'training')
            path = Path(tmp) / 'config.json'
            path.write_text(json.dumps(config))
            result = subprocess.run([sys.executable, str(ROOT / 'finsec.py'), 'train-joint', '--config', str(path)],
                                    cwd=tmp, text=True, capture_output=True, check=True)
            self.assertFalse(json.loads(result.stdout)['execution_requested'])
            self.assertFalse(Path(config['output']).exists())


if __name__ == '__main__':
    unittest.main()
