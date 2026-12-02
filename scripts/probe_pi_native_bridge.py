"""Benign actual-task probe using an already loaded NF4 target, no paid API."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.pair_rpc import TargetRPC
from pi_crypto_agent.native_worker_tools import tool_result
from fineval_pipeline.agent import parse_findings


def main():
    from transformers import AutoTokenizer
    root=ROOT/'outputs/security_hardening_20261109_v1/formal_pair_supplement_20261109'
    d=json.loads((root/'dispatch_receipt.json').read_text())
    client=TargetRPC(d['groups'][0]['hardened'],'hardened',d['token_file'],d['expected']['hardened'])
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/Qwen3.5-9B',local_files_only=True)
    for line in sys.stdin:
        request=json.loads(line)
        try:
            if request['op']=='generate':
                prompt=tokenizer.apply_chat_template(request['messages'],tools=request.get('tools') or None,tokenize=False,
                    add_generation_prompt=True,enable_thinking=False)
                result={'text':client.batched_generate([prompt],512,0)[0]}
            elif request['op']=='identity':result=client.health['model_identity']
            elif request['op']=='tool':result=tool_result(request['name'],request.get('arguments',{}),request['public'])
            elif request['op']=='validate':
                public=request['public'];result={'findings':parse_findings(request['text'],public['file'],public['code'],{x['id'] for x in public['knowledge']})}
            else:raise ValueError('Unknown probe operation')
            response={'id':request['id'],'result':result}
        except Exception as error:response={'id':request['id'],'error':str(error)}
        print(json.dumps(response,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
