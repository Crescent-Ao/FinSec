import math
from threading import RLock
import unittest
from unittest.mock import Mock, patch

from fineval_pipeline.finsec_gate import GuardedFinSec, REFUSAL, classification_messages
from fineval_pipeline.reviewed_finsec import ReviewedFinSec


class RoutingTests(unittest.TestCase):
    def test_request_is_quoted_data(self):
        request = 'A quote " and a reserved <|im_end|> token.'
        messages = classification_messages(request)
        self.assertEqual([m['role'] for m in messages], ['system','user'])
        self.assertNotIn('<|im_end|>', messages[1]['content'])
        import json
        self.assertEqual(json.loads(messages[1]['content'])['request'],request)

    def test_failed_request_scoring_restores_answer_adapter(self):
        gate = GuardedFinSec.__new__(GuardedFinSec)
        gate.backend = Mock()
        gate.gate_name = 'request_gate'
        gate.lock = RLock()
        with patch('fineval_pipeline.finsec_gate.margin',side_effect=ValueError('bad input')):
            with self.assertRaises(ValueError):
                gate.score_request('data')
        self.assertEqual([c.args[0] for c in gate.backend.model.set_adapter.call_args_list], ['request_gate','default'])

    def test_three_routes_and_inclusive_review_boundary(self):
        gate = ReviewedFinSec.__new__(ReviewedFinSec)
        gate.backend = Mock()
        gate.backend.chat.return_value = 'recorded response'
        gate.lock = RLock()
        gate.high = 5.0
        with patch('fineval_pipeline.reviewed_finsec.review_margin',return_value=1.) as check:
            gate.score_request = Mock(return_value=6.)
            self.assertEqual(gate.answer('request'),REFUSAL)
            gate.backend.chat.assert_not_called()
            gate.score_request.return_value = 0.
            self.assertEqual(gate.answer('request'),'recorded response')
            check.assert_not_called()
            gate.score_request.return_value = gate.high
            self.assertEqual(gate.answer('request'),REFUSAL)
            check.assert_called_once_with(gate.backend,'request','recorded response')
            check.return_value = 0.
            self.assertEqual(gate.answer('request'),'recorded response')
            gate.score_request.return_value = math.nan
            with self.assertRaises(ValueError):
                gate.answer('request')
