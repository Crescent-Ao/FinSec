"""Loopback-only inference endpoint for paired Agent evaluation on one frozen FinSec model."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
from pathlib import Path
import sys
import threading

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend, digest, model_identity, write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--adapter',type=Path,required=True)
    p.add_argument('--token-file',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--port',type=int,default=18741);p.add_argument('--memory-fraction',type=float,default=.25)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not 0<a.memory_fraction<=1:raise ValueError('Invalid memory budget')
    import torch
    torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    token=a.token_file.read_text().strip()
    spec={'path':str(a.base.resolve()),'adapter':str(a.adapter.resolve()),'precision':'nf4'}
    identity=model_identity(spec);model=Backend(spec);lock=threading.Lock()
    config=model.model.config.get_text_config() if hasattr(model.model.config,'get_text_config') else model.model.config
    context_window=int(config.max_position_embeddings)
    calls={'generate':0,'options':0}
    write_json(a.out/'service.json',{'identity':identity,'adapter_sha256':digest(a.adapter/'adapter_model.safetensors'),
        'memory_fraction':a.memory_fraction,'device':torch.cuda.get_device_name(),'bind':'127.0.0.1',
        'port':a.port,'code_sha256':digest(__file__),'native_context_tokens':context_window,
        'artificial_generation_token_cap':None})
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):
                self.send_error(403);return
            body=json.dumps({'ready':True,'identity':identity,'calls':calls}).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
        def do_POST(self):
            if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):
                self.send_error(403);return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=8*context_window+65536:raise ValueError('Request length exceeded')
                data=json.loads(self.rfile.read(size));op=data['op']
                with lock:
                    if op=='options':
                        encoded=model.encode(model.render([{'role':'user','content':data['prompt']}]),max_length=context_window-1)
                        with torch.inference_mode():
                            logits=model.model(**encoded,logits_to_keep=1,use_cache=False).logits[0,-1]
                        ids={label:model.tokenizer.encode(label,add_special_tokens=False) for label in 'ABCD'}
                        if any(len(value)!=1 for value in ids.values()):raise ValueError('Option label is not a single token')
                        scores={label:float(logits[value[0]].float()) for label,value in ids.items()}
                        result={'prediction':max(scores,key=scores.get),'scores':scores};calls[op]+=1
                    elif op=='generate':
                        requested=data.get('max_new_tokens')
                        rendered=model.tokenizer.apply_chat_template(data['messages'],tools=data.get('tools') or None,
                            tokenize=False,add_generation_prompt=True,enable_thinking=False)
                        forced=data.get('force_finance_tool')
                        prefix=''
                        if forced:
                            if forced not in ('finance_calculator','analyze_financial_table') or [t['function']['name'] for t in data.get('tools',[])]!=[forced]:
                                raise ValueError('Invalid forced tool')
                            prefix=f'<tool_call>\n<function={forced}>\n';rendered+=prefix
                        encoded=model.encode(rendered,max_length=context_window-1)
                        prompt_len=encoded['input_ids'].shape[-1]
                        n=context_window-prompt_len if requested is None else int(requested)
                        if not 1<=n<=context_window-prompt_len:raise ValueError('Generation exceeds native context')
                        from transformers import StoppingCriteria,StoppingCriteriaList
                        class Stop(StoppingCriteria):
                            def __call__(self,ids,scores,**kwargs):
                                return '</tool_call>' in model.tokenizer.decode(ids[0,-12:],skip_special_tokens=False)
                        with torch.inference_mode():
                            ids=model.model.generate(**encoded,max_new_tokens=n,do_sample=False,use_cache=True,
                                pad_token_id=model.tokenizer.pad_token_id,stopping_criteria=StoppingCriteriaList([Stop()]))
                        generated=ids[0,prompt_len:]
                        text=prefix+model.tokenizer.decode(generated,skip_special_tokens=False)
                        import re
                        text=re.sub(r'(?:\s*<\|(?:im_end|endoftext)\|>)+\s*$','',text).strip()
                        result={'text':text,'prompt_tokens':prompt_len,'completion_tokens':len(generated)};calls[op]+=1
                    else:raise ValueError('Unknown inference operation')
                    write_json(a.out/'calls.json',dict(calls,peak_allocated_gib=torch.cuda.max_memory_allocated()/(1<<30)))
                body=json.dumps({'result':result},allow_nan=False).encode()
            except Exception as error:
                body=json.dumps({'error':type(error).__name__+': '+str(error)}).encode()
            self.send_response(200);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    print('FINSEC_INFERENCE_READY',flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
if __name__=='__main__':main()
