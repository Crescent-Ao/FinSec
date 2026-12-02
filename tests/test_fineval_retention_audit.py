import json
from pathlib import Path
import tempfile
import unittest

from fineval_pipeline.core import fingerprint
from scripts.audit_fineval_retention import validate_predictions


class FinancialRetentionAuditTests(unittest.TestCase):
    def fixture(self, folder):
        questions = [{'subject': 'fictional', 'id': '0', 'answer': 'A'},
                     {'subject': 'fictional', 'id': '1', 'answer': 'B'}]
        identity = {'weights': 'base', 'adapter': 'candidate', 'precision': 'nf4', 'system_prompt': ''}
        context = {'task': 'fineval-academic-val-option-logits-v2', 'model': identity,
                   'data_sha256': 'reference-data', 'limit_per_subject': 0}
        run_id = fingerprint(context)
        summary = {'task': context['task'], 'model_identity': identity, 'data_sha256': 'reference-data',
                   'limit_per_subject': 0, 'fingerprint': run_id, 'examples': 2, 'subjects': 1,
                   'micro_accuracy': .5, 'macro_accuracy': .5,
                   'by_subject': {'fictional': {'correct': 1, 'count': 2, 'accuracy': .5}}}
        predictions = [{'subject': 'fictional', 'id': str(i), 'prediction': 'A',
                        'correct': i == 0, 'fingerprint': run_id} for i in range(2)]
        (folder / 'summary.json').write_text(json.dumps(summary))
        (folder / 'run.json').write_text(json.dumps({'fingerprint': run_id, 'context': context}))
        (folder / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in predictions))
        return questions, summary, predictions

    def test_recomputes_from_reference_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            questions, _, _ = self.fixture(folder)
            _, rows = validate_predictions(folder, questions, 'reference-data')
            self.assertEqual(rows, {('fictional', '0'): True, ('fictional', '1'): False})

    def test_forged_correctness_or_scores_fail(self):
        for mode in ['correctness', 'aggregate', 'reference_answer']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                questions, summary, predictions = self.fixture(folder)
                if mode == 'correctness':
                    predictions[1]['correct'] = True
                elif mode == 'aggregate':
                    summary['micro_accuracy'] = 1.
                else:
                    questions[0]['answer'] = 'C'
                (folder / 'summary.json').write_text(json.dumps(summary))
                (folder / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in predictions))
                with self.assertRaises(ValueError):
                    validate_predictions(folder, questions, 'reference-data')

    def test_partial_duplicate_wrong_run_and_extra_predictions_fail(self):
        for mode in ['partial', 'duplicate', 'wrong_run', 'extra']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                questions, _, predictions = self.fixture(folder)
                if mode == 'partial': predictions.pop()
                if mode == 'duplicate': predictions.append(predictions[0])
                if mode == 'wrong_run': predictions[0]['fingerprint'] = 'other-model'
                if mode == 'extra': predictions[0]['id'] = 'unlisted'
                (folder / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in predictions))
                with self.assertRaises(ValueError):
                    validate_predictions(folder, questions, 'reference-data')


if __name__ == '__main__':
    unittest.main()
