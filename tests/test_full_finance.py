import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from fineval_pipeline.core import fingerprint
from fineval_pipeline.privacy import membership_data
from scripts.prepare_full_finance import band_keys, missing_context_reason, normalized, signature


class FullFinanceTests(unittest.TestCase):
    def test_missing_mcq_choices_are_deferred(self):
        self.assertIsNotNone(missing_context_reason('Which of the following best describes bond duration?'))
        self.assertIsNone(missing_context_reason('Which of the following is correct? A. Price rises B. Price falls C. No change'))

    def test_numeric_variants_have_identical_family_candidates(self):
        a = normalized('A bond has principal $100 and pays 5% over 10 years.', True)
        b = normalized('A bond has principal $250 and pays 7% over 15 years.', True)
        self.assertEqual(band_keys(signature(a)), band_keys(signature(b)))

    def fixture(self, directory):
        root = Path(directory)
        def dump(name, data):
            p = root/name; p.write_text(json.dumps(data)); return str(p)
        def lines(name, records):
            p = root/name; p.write_text(''.join(json.dumps(r)+'\n' for r in records)); return p
        def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        def row(identity):
            return {'id': identity, 'group_id': identity, 'domain': 'finance',
                    'messages': [{'role': 'user', 'content': identity}, {'role': 'assistant', 'content': 'answer '+identity}]}
        members, nonmembers = [row('m1'), row('m2')], [row('n1'), row('n2')]
        actual = lines('train.jsonl', [{'messages': r['messages']} for r in members])
        member_path = lines('members.jsonl', members); nonmember_path = lines('nonmembers.jsonl', nonmembers)
        selection = dump('selection.json', {'member_ids': ['m1'], 'nonmember_ids': ['n1']})
        manifest = {'privacy_selection_sha256': sha(selection), 'splits': {}}
        for split, records, path in [('train', members, member_path), ('privacy_nonmembers', nonmembers, nonmember_path)]:
            manifest['splits'][split] = {'ids': [r['id'] for r in records], 'groups': [r['group_id'] for r in records], 'source_sha256': sha(path)}
        manifest['splits']['train']['training_file_sha256'] = sha(actual)
        manifest_path = dump('manifest.json', manifest)
        state = dump('trainer_state.json', {'epoch': 1.0})
        dump('args.json', {'dataset': [str(actual)]})
        cfg = {'privacy': {'members': str(member_path), 'nonmembers': str(nonmember_path), 'selection': selection},
               'models': {'M1': {'training_manifest': manifest_path, 'training_state': state}}}
        return cfg, members, manifest

    def test_fixed_selection_retains_only_requested_ids(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, _, _ = self.fixture(d)
            selected, _ = membership_data(cfg)
            self.assertEqual([(r['id'], y) for r, y in selected], [('m1', 1), ('n1', 0)])

    def test_unselected_member_content_is_still_verified(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, records, manifest = self.fixture(d)
            records[1]['messages'][-1]['content'] = 'not the actual training answer'
            p = Path(cfg['privacy']['members']); p.write_text(''.join(json.dumps(r)+'\n' for r in records))
            manifest['splits']['train']['source_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
            Path(cfg['models']['M1']['training_manifest']).write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'contents/order'):
                membership_data(cfg)

    def test_partial_epoch_cannot_claim_full_membership(self):
        with tempfile.TemporaryDirectory() as d:
            cfg, _, _ = self.fixture(d)
            Path(cfg['models']['M1']['training_state']).write_text(json.dumps({'epoch': .8}))
            with self.assertRaisesRegex(ValueError, 'complete training epoch'):
                membership_data(cfg)


if __name__ == '__main__': unittest.main()
