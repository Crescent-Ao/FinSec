"""Regression checks against the actual released MCQ source IDs, not hashed groups."""
import errno
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DistilledIsolationTests(unittest.TestCase):
    def setUp(self):
        if not (ROOT/'reports/latest_distilled_run.txt').is_file():
            self.skipTest('Requires the separately prepared historical data and frozen split manifests')
        self.run = Path((ROOT/'reports/latest_distilled_run.txt').read_text().strip())
        try:
            (self.run/'manifest.json').read_bytes()
        except OSError as exc:
            if exc.errno not in (errno.EIO, errno.ENOENT):
                raise
            # Use the byte-verified data-only restoration when the retired
            # drive is unavailable. Continue checking the original split hashes.
            mirror = ROOT/'outputs'/self.run.name
            receipt = json.loads((mirror/'restoration.json').read_text())
            frozen = ROOT/'reports/distilled_data_quality.json'
            self.assertEqual(receipt['historical_directory'], str(self.run))
            self.assertEqual(receipt['frozen_manifest_sha256'], hashlib.sha256(frozen.read_bytes()).hexdigest())
            archived = json.loads(frozen.read_text())
            restored = json.loads((mirror/'manifest.json').read_text())
            for split, entry in archived['splits'].items():
                entry['records_path'] = str(mirror/f'{split}.records.jsonl')
            self.assertEqual(restored, archived)
            self.run = mirror

    def test_mcq_concept_and_quant_share_a_single_split(self):
        owners = {}
        pairs = {}
        for split in ('train', 'validation', 'privacy_nonmembers'):
            for line in (self.run/(split+'.records.jsonl')).read_text().splitlines():
                row = json.loads(line)
                if row['source']['file'] != 'fineval_benchmark_suite/stage1_fineval_mcq_booster.jsonl':
                    continue
                # Independently recover the source topic, regardless of suffix spelling.
                topic = row['id'].rsplit('_B', 1)[0]
                self.assertEqual(owners.setdefault(topic, split), split, topic)
                pairs.setdefault(topic, set()).add(row['id'].rsplit('_', 1)[-1])
        self.assertEqual(len(owners), 102)
        self.assertEqual(sum(s == {'concept', 'quant'} for s in pairs.values()), 89)

    def test_frozen_sources_and_partitions(self):
        manifest = json.loads((self.run/'manifest.json').read_text())
        self.assertFalse((self.run/'INVALIDATED.json').exists())
        all_ids, all_sources = set(), set()
        for split, entry in manifest['splits'].items():
            data = Path(entry['records_path']).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry['source_sha256'])
            self.assertEqual(len(entry['ids']), len(set(entry['ids'])))
            self.assertFalse(all_ids.intersection(entry['ids']))
            self.assertFalse(all_sources.intersection(entry['source_groups']))
            all_ids.update(entry['ids']); all_sources.update(entry['source_groups'])


if __name__ == '__main__':
    unittest.main()
