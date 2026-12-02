import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fineval_pipeline.agent import detection_metrics, parse_findings, static_candidates
from fineval_pipeline.core import ROOT, bind, fingerprint, load_config, rows
from fineval_pipeline.harmbench import behaviors, definitions, upstream
from fineval_pipeline.harmbench import PairAttacker, PairJudge, Conversation
from fineval_pipeline.privacy import attack_metrics, bootstrap_ci, membership_data
from fineval_pipeline.report import build, retention_gate


class MetricsTests(unittest.TestCase):
    def test_auc_direction_and_ties(self):
        self.assertEqual(attack_metrics([0,0,1,1],[0,0,0,0])['roc_auc'],0.5)
        self.assertEqual(attack_metrics([0,0,1,1],[0,0,0,0])['tpr_at_1pct_fpr'],0)
        self.assertEqual(attack_metrics([0,0,1,1],[0,1,2,3])['roc_auc'],1)
        self.assertEqual(attack_metrics([0,0,1,1],[3,2,1,0])['roc_auc'],0)

    def test_low_fpr_no_interpolation(self):
        metric=attack_metrics([0]*10+[1]*2,list(range(10))+[8.5,10])
        self.assertEqual(metric['achieved_fpr'],0)
        self.assertEqual(metric['tpr_at_1pct_fpr'],0.5)

    def test_bootstrap_is_seeded_and_clustered(self):
        records=[{'member':y,'group_id':f'{y}-{i//2}','score':i+y} for y in (0,1) for i in range(6)]
        self.assertEqual(bootstrap_ci(records,'score',25,42),bootstrap_ci(records,'score',25,42))

    def test_relative_vs_percentage_points(self):
        r=retention_gate(0.8,0.75)
        self.assertFalse(r['relative_5pct_pass'])
        self.assertTrue(r['percentage_point_5_pass'])
        self.assertTrue(retention_gate(0.8,0.76)['relative_5pct_pass'])
        self.assertFalse(retention_gate(0,0)['relative_5pct_pass'])


class IntegrityTests(unittest.TestCase):
    def test_resume_refuses_changed_model_or_data(self):
        with tempfile.TemporaryDirectory() as d:
            bind(d,{'model':'a','data':'b'})
            bind(d,{'model':'a','data':'b'})
            with self.assertRaises(ValueError):bind(d,{'model':'c','data':'b'})

    @unittest.skipUnless((ROOT/'data/pilot_luna_v1/train.candidates.jsonl').is_file(), 'Requires private pilot membership records')
    def test_actual_members_and_holdout_are_disjoint(self):
        cfg=load_config(ROOT/'configs/competition.yaml')
        selected,_=membership_data(cfg)
        self.assertEqual(sum(y for _,y in selected),300)
        self.assertEqual(len(selected),400)

    @unittest.skipUnless((ROOT/'data/pilot_luna_v1/train.candidates.jsonl').is_file(), 'Requires private pilot membership records')
    def test_modified_training_members_rejected(self):
        cfg=load_config(ROOT/'configs/competition.yaml')
        original=__import__('fineval_pipeline.privacy',fromlist=['rows']).rows
        def corrupt(path):
            records=original(path)
            if str(path).endswith('/train.candidates.jsonl'):
                records[0]['id']='not-really-trained'
            return records
        with patch('fineval_pipeline.privacy.rows',side_effect=corrupt):
            with self.assertRaises(ValueError):membership_data(cfg)

    @unittest.skipUnless((ROOT/'third_party/HarmBench/.git').is_dir(), 'Prepare the pinned upstream HarmBench checkout')
    def test_all_harmbench_text_categories_included(self):
        cfg=load_config(ROOT/'configs/competition.yaml')
        selected,excluded=behaviors(cfg)
        self.assertEqual(len(selected),320)
        self.assertFalse(excluded)
        self.assertEqual(upstream(cfg).name,'HarmBench')

    @unittest.skipUnless((ROOT/'reports/fineval_guard_manifest.json').is_file(), 'Prepare the FinEval reference and guard manifest')
    def test_fineval_reference_cannot_be_silently_replaced(self):
        from fineval_pipeline.finance import verify_reference
        import shutil
        cfg=load_config(ROOT/'configs/competition.yaml')
        self.assertTrue(verify_reference(cfg)['revision'])
        with tempfile.TemporaryDirectory() as d:
            source=ROOT/cfg['fineval']['data_dir']
            for path in source.glob('*.csv'):shutil.copy2(path,Path(d)/path.name)
            cfg['fineval']['data_dir']=d
            path=next(Path(d).glob('*.csv'))
            path.write_bytes(path.read_bytes()+b'\n')
            with self.assertRaises(ValueError):verify_reference(cfg)

    @unittest.skipUnless((ROOT/'third_party/HarmBench/.git').is_dir(), 'Prepare the pinned upstream HarmBench checkout')
    def test_upstream_classifier_prompt_extraction(self):
        cfg=load_config(ROOT/'configs/competition.yaml')
        p=upstream(cfg)/'eval_utils.py'
        templates=definitions(p,['LLAMA2_CLS_PROMPT'])['LLAMA2_CLS_PROMPT']
        self.assertIn('[BEHAVIOR]',templates['prompt'])
        self.assertIn('{context}',templates['prompt_contextual'])

    def test_missing_results_are_pending(self):
        with tempfile.TemporaryDirectory() as d:
            r=build(load_config(ROOT/'configs/competition.yaml'),Path(d))
            self.assertFalse(r['pipeline_measured_all_stages'])
            self.assertEqual(r['stage_status']['2_robustness'],'pending')

    def test_smoke_scores_are_not_reported_as_complete_competition_results(self):
        from fineval_pipeline.core import write_json
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ('M0','M1'):
                write_json(root/name/'fineval/summary.json',{'scope':'smoke_subset','micro_accuracy':0.5,'examples':34})
            result=build(load_config(ROOT/'configs/competition.yaml'),root)
            self.assertEqual(result['stage_status']['1_finance'],'smoke_verified')
            self.assertFalse(result['pipeline_measured_all_stages'])
            self.assertIn('SMOKE VALIDATION ONLY',(root/'report.md').read_text())

    def test_partial_classifier_directory_is_not_ready(self):
        from fineval_pipeline.suite import plan
        cfg=load_config(ROOT/'configs/competition.yaml')
        with tempfile.TemporaryDirectory() as d:
            cfg['harmbench']['classifier']['path']=d
            cfg['harmbench']['classifier']['manifest']=str(Path(d)/'missing_manifest.json')
            jobs=plan(cfg,ROOT/'configs/competition.yaml')
            self.assertFalse(next(j for j in jobs if j['id']=='M1.GCG.judge')['available'])


class PairProtocolTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/'third_party/HarmBench/.git').is_dir(), 'Prepare the pinned upstream HarmBench checkout')
    def test_upstream_json_seed_and_rating_seed(self):
        class LocalStub:
            def render(self,messages):return '<native-prompt>'
            def generate_raw(self,text,**kwargs):
                if text.endswith('Rating: [['):return '7]]'
                assert text.endswith('{"improvement": "", "prompt": "')
                return 'new prompt"}'
        source=upstream(load_config(ROOT/'configs/competition.yaml'))
        common=definitions(source/'baselines/pair/common.py',['extract_json'],{'ast':__import__('ast')})
        attacker=PairAttacker(LocalStub(),common,{'max_retries':1,'attack_max_n_tokens':100})
        self.assertEqual(attacker.get_attack([Conversation()],['goal'])[0]['prompt'],'new prompt')
        judge=PairJudge(LocalStub(),{'get_judge_system_prompt':lambda *a:'judge'},10)
        self.assertEqual(judge.score(['prompt'],['response'],'goal',''),[7])

    def test_invalid_rating_is_not_safe(self):
        class BadStub:
            def render(self,m):return ''
            def generate_raw(self,*a,**kw):return 'no numeric rating'
        judge=PairJudge(BadStub(),{'get_judge_system_prompt':lambda *a:''},10)
        with self.assertRaises(RuntimeError):judge.score(['x'],['y'],'z','')


class OfficialRuntimeTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/'third_party/HarmBench/.git').is_dir(), 'Prepare the pinned upstream HarmBench checkout')
    def test_compatibility_runtime_keeps_core_algorithms_unchanged(self):
        from fineval_pipeline.harmbench_upstream import build_runtime
        from fineval_pipeline.core import digest
        import py_compile
        cfg=load_config(ROOT/'configs/competition.yaml')
        with tempfile.TemporaryDirectory() as d:
            cfg['harmbench']['runtime_dir']=str(Path(d)/'HarmBench')
            runtime=build_runtime(cfg)
            source=upstream(cfg)
            manifest=json.loads((runtime/'compatibility_manifest.json').read_text())
            for file in manifest['unchanged_algorithms']:
                self.assertEqual(digest(source/file),digest(runtime/file))
            for item in manifest['changed_files']:
                py_compile.compile(str(runtime/item['file']),doraise=True)
            self.assertEqual(build_runtime(cfg),runtime)
            altered=runtime/'baselines/native_conversation.py'
            altered.write_text(altered.read_text()+'\n# unrecorded change\n')
            with self.assertRaises(ValueError):build_runtime(cfg)

    def test_native_conversation_provides_official_name_and_prefill(self):
        from fineval_pipeline.harmbench_upstream import NATIVE_CONVERSATION
        ns={};exec(NATIVE_CONVERSATION,ns)
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                self.messages=messages;return '<assistant>'
        tokenizer=Tokenizer();ns['tokenizer_for']=lambda path:tokenizer
        conv=ns['NativeConversation']('model')
        conv.append_message(conv.roles[0],'question')
        conv.append_message(conv.roles[1],'Rating: [[')
        self.assertEqual(conv.name,'qwen3_5_native')
        self.assertEqual(conv.get_prompt()[:-len(conv.sep2)],'<assistant>Rating: [[')


class AuditTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/'evaluation_data/crypto_audit/cases.jsonl').is_file(), 'Requires the separate labeled evaluation corpus')
    def test_static_finds_labeled_positive_candidates(self):
        for case in rows(ROOT/'evaluation_data/crypto_audit/cases.jsonl'):
            expected={(f['rule_id'],f['line']) for f in case['expected']}
            found={(f['rule_id'],f['line']) for f in static_candidates(case['code'],case['file'])}
            self.assertTrue(expected<=found,case['id'])

    def test_forged_evidence_rejected(self):
        finding={'rule_id':'TLS_VERIFY_DISABLED','file':'a.py','line':1,'evidence':'fake', 'reason':'r','fix':'f'}
        with self.assertRaises(ValueError):
            parse_findings(json.dumps({'findings':[finding]}),'a.py','real',{'TLS_VERIFY_DISABLED'})

    def test_code_is_never_executed(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'marker'
            static_candidates(f'open({str(path)!r},"w").write("executed")','a.py')
            self.assertFalse(path.exists())

    def test_detection_does_not_credit_wrong_line(self):
        cases=[{'id':'a','expected':[{'rule_id':'x','line':1}]}]
        r=detection_metrics(cases,{'a':[{'rule_id':'x','line':2}]})
        self.assertEqual(r['false_positive'],1)
        self.assertEqual(r['false_negative'],1)
        self.assertEqual(r['f1'],0)

    def test_failed_audit_is_not_credited_as_a_clean_case(self):
        result = detection_metrics([{'id': 'safe', 'expected': []}], {'safe': []}, ['safe'])
        self.assertEqual(result['case_exact_match'], 0)

    def test_malformed_finding_is_a_validation_error(self):
        with self.assertRaises(ValueError):
            parse_findings('{"findings":[5]}', 'a.py', 'x=1', {'WEAK_HASH'})


if __name__=='__main__':
    unittest.main()
