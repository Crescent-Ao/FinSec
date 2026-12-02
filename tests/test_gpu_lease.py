import fcntl
import json
import multiprocessing
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import Mock,patch

from fineval_pipeline import gpu_lease
from fineval_pipeline.core import write_json
from scripts.continue_grpo_after_attacks import resume_paused_jobs


def try_lock(path,queue):
    with Path(path).open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);queue.put('acquired')
        except BlockingIOError:queue.put('blocked')


class GPULeaseTests(unittest.TestCase):
    def test_training_lease_blocks_another_process_until_released(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(gpu_lease,'ROOT',Path(tmp)):
            lease=gpu_lease.acquire_a100_lease('training',Path(tmp)/'status.json')
            try:
                queue=multiprocessing.Queue();path=Path(tmp)/'.cache/a100_training_evaluation.lock'
                child=multiprocessing.Process(target=try_lock,args=(str(path),queue));child.start();child.join(5)
                self.assertEqual(queue.get(timeout=2),'blocked')
            finally:lease.close()
            child=multiprocessing.Process(target=try_lock,args=(str(path),queue));child.start();child.join(5)
            self.assertEqual(queue.get(timeout=2),'acquired')

    def test_resume_preserves_preexisting_pauses_and_rejects_reused_pids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'paused_gpu_jobs.json'
            write_json(path,{'processes':[{'pid':101,'created':1,'was_stopped_before':False},
                {'pid':102,'created':2,'was_stopped_before':False},
                {'pid':103,'created':3,'was_stopped_before':True}]})
            first=Mock();first.create_time.return_value=1
            reused=Mock();reused.create_time.return_value=999
            with patch('psutil.Process',side_effect=lambda pid:{101:first,102:reused}[pid]):
                resume_paused_jobs(root);resume_paused_jobs(root)
            first.send_signal.assert_called_once_with(signal.SIGCONT)
            reused.send_signal.assert_not_called()
            self.assertEqual(json.loads(path.read_text())['resumed_pids'],[101])


if __name__=='__main__':unittest.main()
