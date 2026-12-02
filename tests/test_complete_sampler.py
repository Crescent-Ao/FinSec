import math
import unittest
from unittest.mock import patch

from scripts.merged_training_audit import CompleteBatchSampler


class CompleteSamplerTests(unittest.TestCase):
    def test_no_omissions_and_equal_rank_batches_at_division_boundaries(self):
        for n in (1, 2, 11, 12, 13, 23, 24, 25, 35, 36, 37, 101):
            for micro in (2, 4):
                for grouped in (False, True):
                    ranks=[];batch_counts=[]
                    for rank in range(3):
                        with patch('torch.distributed.is_initialized',return_value=True), patch('torch.distributed.get_world_size',return_value=3), patch('torch.distributed.get_rank',return_value=rank):
                            sampler=CompleteBatchSampler(n,batch_size=micro,shuffle=True,drop_last=False,data_seed=42,
                                                         group_by_length=grouped,lengths=list(range(1,n+1)))
                            batches=list(sampler);self.assertEqual(len(sampler),len(batches))
                            self.assertEqual(batches,list(sampler))
                        ranks.extend(i for batch in batches for i in batch);batch_counts.append(len(batches))
                    self.assertEqual(set(ranks),set(range(n)),(n,micro,grouped))
                    self.assertEqual(len(ranks),math.ceil(n/3)*3)
                    self.assertEqual(len(set(batch_counts)),1)


if __name__=='__main__':unittest.main()
