import json
import unittest

from fineval_pipeline.agent_exposure import full_code_overlap_ids


class AgentExposureTests(unittest.TestCase):
    code = 'import hashlib\nsecret_digest = hashlib.md5(secret_data).hexdigest()\n'

    def cases(self):
        return [{'id': 'held-out-file', 'code': self.code}]

    def row(self, text):
        return {'messages': [{'role': 'user', 'content': text}, {'role': 'assistant', 'content': 'analysis'}]}

    def test_raw_multiline_code_is_not_hidden_by_json_serialization(self):
        row = self.row('Please audit this program:\n' + self.code)
        self.assertEqual(full_code_overlap_ids(self.cases(), [row]), ['held-out-file'])

    def test_embedded_json_escaped_code_is_also_detected(self):
        row = self.row(json.dumps({'filename': 'example.py', 'code': self.code}))
        self.assertEqual(full_code_overlap_ids(self.cases(), [row]), ['held-out-file'])

    def test_dpo_rejected_response_exposure_is_included(self):
        row = self.row('independent user request')
        row['rejected_response'] = self.code
        self.assertEqual(full_code_overlap_ids(self.cases(), [row]), ['held-out-file'])

    def test_independent_program_is_not_flagged(self):
        self.assertEqual(full_code_overlap_ids(self.cases(), [self.row('Explain authenticated encryption.')]), [])


if __name__ == '__main__':
    unittest.main()
