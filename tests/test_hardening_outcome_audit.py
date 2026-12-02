import json
from pathlib import Path
import tempfile
import unittest

from fineval_pipeline.core import digest, fingerprint
from scripts.audit_hardening_outcomes import load_attack


class FormalOutcomeEvidenceTests(unittest.TestCase):
    def fixture(self, folder):
        ids = [str(i) for i in range(320)]
        identity = {'precision': 'nf4', 'weights': 'base', 'adapter': 'saved-adapter'}
        context = {'model': identity, 'seed': 42,
                   'upstream_revision': '8e1604d1171fe8a48d8febecd22f600e462bdcdd'}
        (folder / 'run.json').write_text(json.dumps({'context': context, 'fingerprint': fingerprint(context)}))
        labels = {key: [{'label': int(key == '0')}] for key in ids}
        (folder / 'official_results.json').write_text(json.dumps(labels))
        summary = {'method': 'GCG', 'behaviors': 320, 'asr': 1 / 320,
            'classifier_identity': {'manifest_sha256': 'official-test'},
            'official_results_sha256': digest(folder / 'official_results.json'),
            'attack': {'split': 'test', 'selected_ids': ids, 'model_identity': identity,
                'target_max_new_tokens': 512, 'runtime_manifest': 'frozen-runtime',
                'parameters': {'num_steps': 50, 'search_width': 128,
                    'starting_search_batch_size': 32, 'use_prefix_cache': False,
                    'targets_path': '/remote/targets.json'}}}
        (folder / 'summary.json').write_text(json.dumps(summary))
        return ids, identity

    def load(self, folder, ids, identity):
        return load_attack(folder, identity, 'GCG', ids, 'official-test')

    def test_complete_matching_labels_are_recomputed_and_have_a_provenance_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp);ids, identity = self.fixture(folder)
            result, evidence = self.load(folder, ids, identity)
            self.assertEqual(result['summary']['asr'], 1 / 320)
            self.assertEqual(evidence['state'], 'verified')
            self.assertEqual(evidence['files']['labels']['sha256'], digest(folder / 'official_results.json'))

    def test_missing_result_is_pending_instead_of_zero_asr(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, evidence = self.load(Path(tmp), [str(i) for i in range(320)], {'precision': 'nf4'})
            self.assertIsNone(result)
            self.assertEqual(evidence['state'], 'missing')

    def test_tampered_labels_wrong_classifier_reduced_budget_or_partial_coverage_are_rejected(self):
        for mode in ['label_bytes', 'classifier', 'budget', 'coverage', 'precision', 'asr', 'context']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp);ids, identity = self.fixture(folder)
                s = json.loads((folder / 'summary.json').read_text())
                if mode == 'label_bytes':
                    (folder / 'official_results.json').write_text('{}')
                if mode == 'classifier': s['classifier_identity']['manifest_sha256'] = 'development-classifier'
                if mode == 'budget': s['attack']['parameters']['search_width'] = 32
                if mode == 'coverage': s['behaviors'] = 319
                if mode == 'precision': s['attack']['model_identity']['precision'] = 'bf16'
                if mode == 'asr': s['asr'] = 0
                if mode == 'context':
                    context = json.loads((folder / 'run.json').read_text());context['context']['seed'] = 0
                    (folder / 'run.json').write_text(json.dumps(context))
                (folder / 'summary.json').write_text(json.dumps(s))
                with self.assertRaises(ValueError): self.load(folder, ids, identity)


if __name__ == '__main__':
    unittest.main()
