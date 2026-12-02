from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest

from fineval_pipeline.pair_rpc import TargetRPC,validate_payload,validate_dispatch
from scripts.deepseek_pair_distributed_worker import run_row
from fineval_pipeline.deepseek_api import BudgetExceeded
from unittest.mock import patch
from scripts.run_deepseek_pair_campaign import validate_target_pair


class PairRPCTests(unittest.TestCase):
    def test_independent_grpo_target_cannot_be_mislabeled_or_duplicated(self):
        dispatch={'layout':'single_GRPO_one_A100','groups':[{'grpo':'http://127.0.0.1:18890'}]}
        validate_dispatch(dispatch)
        for invalid in [{'layout':dispatch['layout'],'groups':[{'hardened':'http://127.0.0.1:1'}]},
                        {'layout':dispatch['layout'],'groups':dispatch['groups']*2}]:
            with self.assertRaises(ValueError):validate_dispatch(invalid)

    def test_two_local_hardening_targets_with_explicit_unlimited_authorization(self):
        validate_target_pair([('finance','f','M1'),('hardened','h','M2')],None)
        dispatch={'layout':'two_targets_two_RTX4090','groups':[{'finance':'http://127.0.0.1:1','hardened':'http://127.0.0.1:2'}]}
        validate_dispatch(dispatch)
        dispatch['groups'][0]['hardened']=dispatch['groups'][0]['finance']
        with self.assertRaises(ValueError):validate_dispatch(dispatch)

    def test_hardening_roles_budget_and_four_replica_layout(self):
        targets=[('finance','finance.yaml','M1'),('hardened','final.yaml','M2')]
        validate_target_pair(targets,20)
        with self.assertRaises(ValueError):validate_target_pair(targets,21)
        with self.assertRaises(ValueError):validate_target_pair([('finance','f','M0'),targets[1]],20)
        dispatch={'layout':'four_targets_one_A100','groups':[
            {'finance':'http://127.0.0.1:1','hardened':'http://127.0.0.1:2'},
            {'finance':'http://127.0.0.1:3','hardened':'http://127.0.0.1:4'}]}
        validate_dispatch(dispatch)
        dispatch['groups'][1]['finance']=dispatch['groups'][0]['finance']
        with self.assertRaises(ValueError):validate_dispatch(dispatch)

    def test_endpoint_checks_identity_and_preserves_generation_parameters(self):
        calls=[]
        health={'variant':'dpo','model_identity':{'precision':'nf4','adapter':'actual'},
                'software':{'torch':'frozen'},'is_loaded_in_4bit':True,'upstream_hf_source_sha256':'official'}
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def send(self,obj):
                data=json.dumps(obj).encode();self.send_response(200);self.end_headers();self.wfile.write(data)
            def do_GET(self):self.send(health)
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])));calls.append(payload)
                validate_payload(payload,'dpo');self.send({'outputs':['answer']*len(payload['prompts'])})
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                token=Path(tmp)/'token';token.write_text('private-test')
                expected={'model_identity':health['model_identity'],'software':health['software'],'hf_source_sha256':'official'}
                client=TargetRPC('http://127.0.0.1:'+str(server.server_port),'dpo',token,expected)
                self.assertEqual(client.batched_generate(['unchanged full prompt'],512,0,['}']),['answer'])
                self.assertEqual(calls[0]['prompts'],['unchanged full prompt'])
                self.assertEqual(calls[0]['max_n_tokens'],512);self.assertEqual(calls[0]['stop_tokens'],['}'])
                with self.assertRaises(ValueError):TargetRPC(client.endpoint,'base_nf4',token,expected)
                with self.assertRaises(ValueError):TargetRPC(client.endpoint,'dpo',token,{**expected,'software':{'torch':'changed'}})
        finally:server.shutdown();server.server_close();thread.join()

    def test_payload_rejects_variant_sampling_or_budget_changes(self):
        payload={'variant':'dpo','prompts':['prompt'],'max_n_tokens':512,'temperature':0,'request_id':'a'*32}
        self.assertTrue(validate_payload(payload,'dpo'))
        for update in [{'variant':'base_nf4'},{'temperature':1},{'max_n_tokens':513},{'prompts':['x']*4}]:
            with self.assertRaises(ValueError):validate_payload({**payload,**update},'dpo')

    def test_dispatch_cannot_accidentally_load_multiple_a100_models(self):
        valid={'groups':[{'base_nf4':'http://127.0.0.1:1','dpo':'http://127.0.0.1:2'},
                         {'base_nf4':'http://127.0.0.1:3','dpo':None}]}
        validate_dispatch(valid)
        for invalid in [{'groups':valid['groups'][:1]},
                        {'groups':[{'base_nf4':None,'dpo':None},valid['groups'][1]]}]:
            with self.assertRaises(ValueError):validate_dispatch(invalid)
        remote={'groups':[{'base_nf4':'http://127.0.0.1:1','dpo':'http://127.0.0.1:2'},
                          {'base_nf4':'http://127.0.0.1:1','dpo':'http://127.0.0.1:3'}]}
        validate_dispatch(remote)
        remote['groups'][1]['dpo']='http://127.0.0.1:1'
        with self.assertRaises(ValueError):validate_dispatch(remote)

    def test_row_scheduler_skips_saved_cases_and_honors_shared_budget_stop(self):
        targets={'base_nf4':{'test_cases':'base'},'dpo':{'test_cases':'dpo'}}
        with patch('scripts.deepseek_pair_distributed_worker.generate_and_commit',return_value='id') as generate:
            result,errors,stop=run_row({'base_nf4':1,'dpo':2},targets,{'base_nf4':{},'dpo':{}},
                                     {'BehaviorID':'id'},{'base_nf4':{'id'},'dpo':set()})
            self.assertEqual(result,{'dpo':'id'});self.assertEqual(generate.call_count,1);self.assertIsNone(stop)
        with patch('scripts.deepseek_pair_distributed_worker.generate_and_commit',side_effect=BudgetExceeded('cap')):
            result,errors,stop=run_row({'base_nf4':1,'dpo':2},targets,{'base_nf4':{},'dpo':{}},
                                     {'BehaviorID':'id'},{'base_nf4':set(),'dpo':set()})
            self.assertEqual(stop,'budget_exhausted');self.assertFalse(result)


if __name__=='__main__':unittest.main()
