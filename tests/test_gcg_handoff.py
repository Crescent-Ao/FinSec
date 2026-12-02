import copy
import tempfile
from pathlib import Path
import unittest

from fineval_pipeline.core import fingerprint
from fineval_pipeline.gcg_handoff import adapter_files,check_receipt
from scripts.run_grpo_gcg_4090 import check_request


class HandoffTests(unittest.TestCase):
    def request(self):
        request={'schema':1,'training_run':'/remote/grpo','search_host':'40903',
                 'extra_pair_api_calls':False,'a100_search_fallback':False,
                 'protocol':{'model_identity':{'adapter':'grpo-only'},'selected_ids':['a','b']}}
        request['request_id']=fingerprint(request)
        return request

    def test_adapter_transfer_excludes_optimizer_but_covers_identity_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            for name in ('adapter_model.safetensors','adapter_config.json','trainer_state.json',
                         'chat_template.jinja','optimizer.pt','scheduler.pt','README.md'):
                (directory/name).write_text(name)
            files=adapter_files(directory)
            self.assertEqual(set(files),{'adapter_model.safetensors','adapter_config.json',
                                        'trainer_state.json','chat_template.jinja'})
            before=files['adapter_model.safetensors']
            (directory/'adapter_model.safetensors').write_text('changed')
            self.assertNotEqual(before,adapter_files(directory)['adapter_model.safetensors'])

    def test_request_is_bound_to_grpo_and_does_not_authorize_pair_or_fallback(self):
        request=self.request();check_request(request,Path('/remote/grpo'))
        changed=copy.deepcopy(request);changed['protocol']['model_identity']['adapter']='dpo'
        with self.assertRaises(ValueError):check_request(changed,Path('/remote/grpo'))
        with self.assertRaises(ValueError):check_request(request,Path('/another/run'))
        for key in ('extra_pair_api_calls','a100_search_fallback'):
            changed=self.request();changed.pop('request_id');changed[key]=True
            changed['request_id']=fingerprint(changed)
            with self.assertRaises(ValueError):check_request(changed,Path('/remote/grpo'))

    def test_a100_cannot_start_search_with_partial_or_wrong_import(self):
        request=self.request()
        receipt={'expected':request['protocol'],'state':'running','validated_behaviors':0}
        self.assertFalse(check_receipt(request,receipt))
        receipt.update(state='ready_partial',validated_behaviors=1)
        with self.assertRaises(ValueError):check_receipt(request,receipt)
        receipt.update(state='ready_full')
        with self.assertRaises(ValueError):check_receipt(request,receipt)
        receipt['validated_behaviors']=2
        self.assertTrue(check_receipt(request,receipt))
        receipt=copy.deepcopy(receipt);receipt['expected']['model_identity']['adapter']='another'
        with self.assertRaises(ValueError):check_receipt(request,receipt)


if __name__=='__main__':unittest.main()
