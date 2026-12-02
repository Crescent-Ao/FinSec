import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from fineval_pipeline import candidate_audit, privacy
from scripts.interpolate_finsec_adapter import midpoint


class CandidateReviewTests(unittest.TestCase):
    def test_only_local_decisions_accept_evidence_and_letter_bias_cancels(self):
        code = 'import hashlib\ndef check(data):\n    return hashlib.md5(data).digest()'
        backend = Mock()
        backend.options.side_effect = [('A', {'A': 2, 'B': 0}), ('B', {'A': 1, 'B': 4})]
        result = candidate_audit.review(code, 'input.py', candidate_audit.load_rules(), backend)
        finding, = result['findings']
        self.assertEqual((finding['file'], finding['line'], finding['rule_id']), ('input.py', 3, 'WEAK_HASH'))
        self.assertEqual(finding['evidence'], code.splitlines()[2].strip())
        self.assertEqual(result['model_forwards'], 2)
        backend.options.side_effect = None
        backend.options.return_value = ('A', {'A': 2, 'B': 0})
        self.assertEqual(candidate_audit.review(code, 'input.py', candidate_audit.load_rules(), backend)['findings'], [])

    def test_midpoint_represents_average_updates_even_with_rescaled_factors(self):
        a = torch.tensor([[2., 3., 1.]], dtype=torch.float64)
        b = torch.tensor([[1.], [4.]], dtype=torch.float64)
        a1, b1 = a * 4, b * 0.75
        new_a, new_b, residual, _ = midpoint(a, b, a1, b1)
        torch.testing.assert_close(new_b @ new_a, (b @ a + b1 @ a1) / 2)
        self.assertLess(residual, 1e-22)

    def test_privacy_serial_and_ordered_replicas_use_same_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'source'
            src.write_text('fixture')
            cfg = {'seed': 42, 'privacy': {'members': str(src), 'nonmembers': str(src),
                   'min_k_fraction': .2, 'bootstrap_replicates': 3}}
            sample = [({'id': str(i), 'group_id': str(i), 'domain': 'test', 'messages': [i]}, i % 2)
                      for i in range(4)]
            backend = Mock()
            backend.answer_logprobs.side_effect = lambda m: [-m[0]-1, -0.5]
            with patch.object(privacy, 'membership_data', return_value=(sample, {})):
                privacy.evaluate(cfg, 'candidate', backend, {}, root/'serial', root)
                def distributed(messages):
                    return (backend.answer_logprobs(m) for m in messages)
                privacy.evaluate(cfg, 'candidate', None, {}, root/'parallel', root, map_logprobs=distributed)
                for filename in ('scores.jsonl', 'summary.json'):
                    self.assertEqual((root/'serial'/filename).read_bytes(), (root/'parallel'/filename).read_bytes())
                self.assertEqual(backend.answer_logprobs.call_count, 8)
                privacy.evaluate(cfg, 'candidate', None, {}, root/'parallel', root)
                path = root/'parallel/scores.jsonl'
                extra = dict(json.loads(path.read_text().splitlines()[0]), id='outside')
                with path.open('a') as f:
                    f.write(json.dumps(extra) + '\n')
                with self.assertRaises(ValueError):
                    privacy.evaluate(cfg, 'candidate', None, {}, root/'parallel', root)
