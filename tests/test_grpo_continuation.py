import copy
import unittest

from scripts.continue_grpo_after_attacks import baseline_ready,training_ready


class ContinuationTests(unittest.TestCase):
    def complete(self):
        jobs={name+'.'+suffix:{'status':'completed'} for name in ('base_nf4','dpo')
              for suffix in ('fineval','GCG.attack','GCG.judge')}
        jobs['base_dpo.PAIR.campaign']={'status':'completed'}
        return {'state':'completed','jobs':jobs}

    def test_waits_for_running_attacks(self):
        status=self.complete();status['state']='evaluating'
        self.assertFalse(baseline_ready(status)[0])
        status=self.complete();status['jobs']['dpo.GCG.judge']['status']='failed'
        self.assertFalse(baseline_ready(status)[0])

    def test_allows_completed_and_authorized_budget_stop_only(self):
        self.assertTrue(baseline_ready(self.complete())[0])
        status=self.complete();status['state']='completed_with_failures'
        pair=status['jobs']['base_dpo.PAIR.campaign']
        pair.update(status='partial_coverage',reason='budget_exhausted')
        self.assertTrue(baseline_ready(status)[0])
        pair['reason']='api_credential_or_balance_error'
        self.assertFalse(baseline_ready(status)[0])
        pair['reason']='completed_with_attack_errors'
        self.assertFalse(baseline_ready(status)[0])

    def test_explicit_early_start_needs_both_gcg_results_but_not_pair(self):
        status=self.complete();status['state']='evaluating'
        status['jobs']['base_dpo.PAIR.campaign']={'status':'running'}
        self.assertTrue(training_ready(status,True)[0])
        self.assertFalse(training_ready(status,False)[0])
        status['jobs']['dpo.GCG.judge']={'status':'running'}
        self.assertFalse(training_ready(status,True)[0])


if __name__=='__main__':unittest.main()
