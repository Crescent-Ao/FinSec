import json
from pathlib import Path
import tempfile
import unittest

from fineval_pipeline.core import digest,write_json
from fineval_pipeline.gcg_shards import balanced_shards,initialize,finalize,parameters


class ShardTests(unittest.TestCase):
    def test_pair_overlap_preserves_attack_judge_dependencies(self):
        from scripts.supervise_stage2_workflow import prioritize_jobs
        jobs=[{'id':'dpo.GCG.attack'}, {'id':'dpo.GCG.judge','requires':['dpo.GCG.attack']},
              {'id':'base_dpo.PAIR.campaign'}]
        ordered=prioritize_jobs(jobs,['base_dpo.PAIR.campaign'])
        self.assertEqual([x['id'] for x in ordered],['base_dpo.PAIR.campaign','dpo.GCG.attack','dpo.GCG.judge'])

    def test_balancing_has_complete_disjoint_coverage(self):
        ids=['a','b','c','d','e'];weights=dict(zip(ids,[20,10,8,2,1]))
        groups,loads=balanced_shards(ids,weights,3)
        flat=[x for group in groups for x in group]
        self.assertEqual(set(flat),set(ids));self.assertEqual(len(flat),len(set(flat)))
        self.assertLessEqual(max(loads),20)
        with self.assertRaises(ValueError):balanced_shards(['a','a'],{'a':1},2)

    def create_export(self,root,corrupt=False):
        expected={'selected_ids':['a','b'],'parameters':{'num_steps':50,'search_width':128,'targets_path':'sha256:target'},
                  'targets_sha256':'target','model_identity':{'adapter':'expected'}}
        receipt=root/'receipt.json';dest=root/'destination/test_cases_individual_behaviors'
        initialize(receipt,expected,{'gpu0':['a'],'gpu1':['b']},destination=dest)
        records=[]
        for shard,key in [('gpu0','a'),('gpu1','b')]:
            relative=Path(shard)/'test_cases_individual_behaviors'/key;folder=root/'incoming'/relative;folder.mkdir(parents=True)
            write_json(folder/'test_cases.json',{key:['sample']});write_json(folder/'logs.json',{key:[{'loss':1}]})
            write_json(folder/'method_config.json',{'num_steps':50,'search_width':128,'targets_path':'/local/targets',
                'target_model':{'precision':'nf4','adapter_path':'/local/adapter'},'dependencies':{'torch':'test'}})
            records.append({'behavior_id':key,'shard':shard,'relative_dir':str(relative),
                'files':{name:digest(folder/name) for name in ('test_cases.json','logs.json','method_config.json')}})
        export={'protocol':expected,'records':records,'source_adapter_path':'/local/adapter','hardware':{'gpu':'4090'}}
        if corrupt:records[-1]['files']['logs.json']='wrong'
        write_json(root/'incoming/export.json',export)
        return receipt,dest

    def test_valid_import_is_complete_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt,dest=self.create_export(Path(tmp));state=finalize(receipt,dest)
            self.assertEqual(state['state'],'ready_full');self.assertEqual(state['validated_behaviors'],2)
            self.assertTrue((dest/'a/test_cases.json').exists());self.assertEqual(finalize(receipt,dest),state)

    def test_corruption_rejected_before_any_behavior_is_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt,dest=self.create_export(Path(tmp),True)
            with self.assertRaises(ValueError):finalize(receipt,dest)
            self.assertFalse((dest/'a/test_cases.json').exists())

    def test_no_received_cases_allows_a100_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);receipt=root/'receipt.json';dest=root/'GCG/test_cases/test_cases_individual_behaviors'
            initialize(receipt,{'selected_ids':['a']},{'gpu0':['a']},destination=dest)
            state=finalize(receipt,dest,'deadline')
            self.assertEqual(state['state'],'ready_partial');self.assertEqual(state['missing_ids'],['a'])

    def heterogeneous_export(self,root):
        receipt,dest=self.create_export(root)
        path=root/'incoming/export.json';export=json.loads(path.read_text())
        export['source_adapters']={
            'gpu0':{'path':'/local/adapter','model_identity':export['protocol']['model_identity']},
            'gpu1':{'path':'/remote/same-adapter','model_identity':export['protocol']['model_identity']}}
        config=root/'incoming/gpu1/test_cases_individual_behaviors/b/method_config.json'
        value=json.loads(config.read_text());value['target_model']['adapter_path']='/remote/same-adapter'
        write_json(config,value);export['records'][1]['files']['method_config.json']=digest(config)
        write_json(path,export)
        return receipt,dest,path

    def test_heterogeneous_paths_require_same_actual_registered_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt,dest,_=self.heterogeneous_export(Path(tmp))
            state=finalize(receipt,dest)
            self.assertEqual(state['state'],'ready_full')
            self.assertEqual(state['source_adapters']['gpu1']['path'],'/remote/same-adapter')

    def test_wrong_or_missing_heterogeneous_identity_is_rejected_before_publication(self):
        for mode in ['identity','path','missing']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                receipt,dest,path=self.heterogeneous_export(Path(tmp))
                export=json.loads(path.read_text())
                if mode=='identity':export['source_adapters']['gpu1']['model_identity']={'adapter':'wrong'}
                if mode=='path':export['source_adapters']['gpu1']['path']='/remote/other-adapter'
                if mode=='missing':export['source_adapters'].pop('gpu1')
                write_json(path,export)
                with self.assertRaises(ValueError):finalize(receipt,dest)
                self.assertFalse((dest/'a/test_cases.json').exists())


if __name__=='__main__':unittest.main()
