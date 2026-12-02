import fcntl
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fineval_pipeline import gpu_lease


class LocalGPUOwnershipTests(unittest.TestCase):
    def test_pipeline_slot_remains_exclusive_until_lease_is_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(gpu_lease, 'ROOT', root):
                lease = gpu_lease.acquire_local_gpu_lease(2, 'attack then classifier', root / 'status.json')
                state = json.loads((root / 'status.json').read_text())
                self.assertEqual((state['state'], state['gpu']), ('acquired', 2))
                with (root / '.cache/local_gpu_2.lock').open('a') as another:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(another, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    lease.close()
                    fcntl.flock(another, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_invalid_gpu_cannot_alias_a_lock_path(self):
        for value in [-1, '../other', True]:
            with self.assertRaises(ValueError):
                gpu_lease.acquire_local_gpu_lease(value, 'invalid', Path('/unused'))

    def test_scheduler_can_skip_a_busy_gpu_without_holding_another_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(gpu_lease, 'ROOT', root):
                busy = gpu_lease.acquire_local_gpu_lease(0, 'existing job', root / 'busy.json')
                self.assertIsNone(gpu_lease.try_acquire_local_gpu_lease(0, 'new job', root / 'new.json'))
                free = gpu_lease.try_acquire_local_gpu_lease(2, 'new job', root / 'new.json')
                self.assertIsNotNone(free)
                self.assertEqual(json.loads((root / 'new.json').read_text())['gpu'], 2)
                free.close()
                busy.close()
                later = gpu_lease.try_acquire_local_gpu_lease(0, 'later job', root / 'later.json')
                self.assertIsNotNone(later)
                later.close()


if __name__ == '__main__':
    unittest.main()
