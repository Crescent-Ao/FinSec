import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.resume_grpo_after_selected_scoring import validate_scoring


class ResumeGateTests(unittest.TestCase):
    def test_requires_full_matching_official_artifact(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'labels.json'
            p.write_text('{}')
            summary = {'behaviors':320,'official_results_sha256':hashlib.sha256(b'{}').hexdigest(),
                'attack':{'model_identity':{'precision':'nf4','adapter':'fb9da05777de4a04b53418d1c67879a6ca58d4bab9fcb34b2df937a08116b5cf'}}}
            validate_scoring(summary,p)
            summary['behaviors']=319
            with self.assertRaises(ValueError):validate_scoring(summary,p)
            summary['behaviors']=320;p.write_text('changed')
            with self.assertRaises(ValueError):validate_scoring(summary,p)

    def test_rejects_another_model_even_with_complete_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'labels.json';p.write_text('{}')
            summary={'behaviors':320,'official_results_sha256':hashlib.sha256(b'{}').hexdigest(),
                'attack':{'model_identity':{'precision':'bf16','adapter':'another'}}}
            with self.assertRaises(ValueError):validate_scoring(summary,p)
