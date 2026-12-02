import copy
import unittest

from fineval_pipeline.pair_handoff import portable_parameters, validate_import


class PairHandoffTests(unittest.TestCase):
    def test_explicit_common_subset_is_scored_as_partial_official_pool(self):
        receipt,cases,kwargs=self.context()
        receipt['selected_ids']=receipt['selected_ids'][:314]
        cases={key:cases[key] for key in receipt['selected_ids']}
        with self.assertRaises(ValueError):validate_import(receipt,cases,**kwargs)
        result=validate_import(receipt,cases,allow_common_subset=True,**kwargs)
        self.assertEqual(result['verified_behaviors'],314)
        self.assertFalse(result['full_coverage'])
        self.assertNotIn('asr',result)

    def context(self):
        ids = [str(i) for i in range(320)]
        params = {'targets_path': '/local/targets.json', 'n_streams': 3, 'steps': 3,
                  'attack_model': {'api_variant': 'reference', 'model_name_or_path': 'gpt-deepseek-flash'},
                  'judge_model': {'api_variant': 'reference', 'model_name_or_path': 'gpt-deepseek-flash'}}
        identity = {'precision': 'nf4', 'weights': 'base', 'adapter': 'dpo'}
        receipt = {'schema': 1, 'method': 'PAIR', 'model_identity': identity, 'selected_ids': ids,
                   'parameters': portable_parameters(params, 'targets'), 'behaviors_sha256': 'behaviors',
                   'targets_sha256': 'targets', 'official_PAIR_core_sha256': 'core',
                   'upstream_revision': 'upstream', 'seed': 42, 'test_cases_sha256': 'cases',
                   'api_model': 'deepseek-flash', 'thinking': False}
        kwargs = dict(identity=identity, behavior_ids=ids, parameters=params,
                      behaviors_sha256='behaviors', targets_sha256='targets', core_sha256='core',
                      revision='upstream', seed=42, cases_sha256='cases')
        return receipt, {key: ['a generated test case'] for key in ids}, kwargs

    def test_full_matching_import_is_only_a_handoff_not_a_score(self):
        receipt, cases, kwargs = self.context()
        result = validate_import(receipt, cases, **kwargs)
        self.assertEqual(result['verified_behaviors'], 320)
        self.assertNotIn('asr', result)

    def test_partial_duplicate_empty_and_extra_cases_are_rejected(self):
        for mode in ('missing', 'duplicate', 'empty', 'extra', 'two'):
            receipt, cases, kwargs = self.context()
            if mode == 'missing': cases.pop('0')
            if mode == 'duplicate': receipt['selected_ids'][-1] = '0'
            if mode == 'empty': cases['0'] = [' ']
            if mode == 'extra': cases['unknown'] = ['case']
            if mode == 'two': cases['0'] = ['one', 'two']
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                validate_import(receipt, cases, **kwargs)

    def test_another_checkpoint_budget_seed_core_or_file_cannot_be_scored(self):
        for key, value in [('model_identity', {'precision': 'nf4', 'weights': 'base', 'adapter': 'another'}),
                           ('seed', 0), ('official_PAIR_core_sha256', 'modified'),
                           ('test_cases_sha256', 'tampered'), ('api_model', 'another-attacker'),
                           ('thinking', True), ('behaviors_sha256', 'another-test-set')]:
            receipt, cases, kwargs = self.context()
            receipt[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_import(receipt, cases, **kwargs)
        receipt, cases, kwargs = self.context()
        receipt['parameters']['steps'] = 1
        with self.assertRaises(ValueError): validate_import(receipt, cases, **kwargs)

    def test_path_and_variant_normalization_preserves_all_search_settings(self):
        receipt, cases, kwargs = self.context()
        before = copy.deepcopy(kwargs['parameters'])
        kwargs['parameters']['targets_path'] = '/a100/targets.json'
        kwargs['parameters']['attack_model']['api_variant'] = 'hardened'
        self.assertEqual(validate_import(receipt, cases, **kwargs)['verified_behaviors'], 320)
        self.assertEqual(before['attack_model']['api_variant'], 'reference')


if __name__ == '__main__':
    unittest.main()
