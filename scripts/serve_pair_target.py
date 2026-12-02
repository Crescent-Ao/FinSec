"""Serve one NF4 target over an authenticated SSH loopback."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,load_config,model_identity,model_spec,write_json
from fineval_pipeline.gcg_shards import versions
from fineval_pipeline.harmbench_pair_api import build_api_runtime
from fineval_pipeline.pair_rpc import validate_payload


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--variant',choices=['base_nf4','dpo','finance','hardened','grpo','safety_tools'],required=True);p.add_argument('--port',type=int,required=True)
    p.add_argument('--token-file',type=Path,required=True);p.add_argument('--run',type=Path,required=True)
    args=p.parse_args();args.run.mkdir(parents=True,exist_ok=True)
    token=args.token_file.read_text().strip()
    if not token or args.token_file.stat().st_mode&0o077:raise ValueError('RPC token must be owner-only')
    cfg=load_config(args.config);runtime=build_api_runtime(cfg);sys.path.insert(0,str(runtime))
    from baselines.pair.language_models import HuggingFace
    import torch
    torch.set_num_threads(4)
    name={'base_nf4':'M0','dpo':'M2','finance':'M1','hardened':'M2','grpo':'M2','safety_tools':'M1'}[args.variant];spec=model_spec(cfg,name)
    identity=model_identity(spec)
    model=HuggingFace(model_name_or_path=spec['path'],adapter_path=spec.get('adapter'),precision='nf4',
        dtype='bfloat16',num_gpus=1,fschat_template='qwen3_5_native',trust_remote_code=False)
    assert model.model.is_loaded_in_4bit
    model.generation_batch_size=3
    health={'variant':args.variant,'model_identity':identity,'software':versions(),
        'is_loaded_in_4bit':bool(model.model.is_loaded_in_4bit),'eos_token_ids':model.eos_token_ids,
        'hardware':torch.cuda.get_device_name(),'upstream_hf_source_sha256':digest(runtime/'baselines/pair/language_models.py')}
    write_json(args.run/'health.json',health)
    generation_lock=threading.Lock();stats={'requests':0,'state':'serving','started_epoch':time.time()}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*unused):pass
        def send(self,status,value):
            data=json.dumps(value,ensure_ascii=False).encode();self.send_response(status)
            self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
        def authorized(self):
            return hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token)
        def do_GET(self):
            if not self.authorized():self.send(403,{'error':'Unauthorized'});return
            if self.path=='/health':self.send(200,health)
            else:self.send(404,{'error':'Unknown endpoint'})
        def do_POST(self):
            if not self.authorized():self.send(403,{'error':'Unauthorized'});return
            try:
                length=int(self.headers.get('Content-Length',0))
                if not 0<=length<=2*1024*1024:raise ValueError('Oversized request')
                payload=json.loads(self.rfile.read(length))
                if self.path=='/shutdown':
                    self.send(200,{'state':'stopping'})
                    threading.Thread(target=self.server.shutdown,daemon=True).start();return
                if self.path!='/generate':self.send(404,{'error':'Unknown endpoint'});return
                fingerprint=validate_payload(payload,args.variant)
                with generation_lock:
                    path=args.run/'requests'/(payload['request_id']+'.json')
                    if path.exists():
                        result=json.loads(path.read_text())
                        if result['fingerprint']!=fingerprint:raise ValueError('Request ID content changed')
                    else:
                        torch.cuda.reset_peak_memory_stats();started=time.monotonic()
                        outputs=model.batched_generate(payload['prompts'],payload['max_n_tokens'],0,payload['stop_tokens'])
                        result={'outputs':outputs,'fingerprint':fingerprint,'seconds':time.monotonic()-started,
                            'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                            'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}
                        write_json(path,result);stats['requests']+=1;stats['updated_epoch']=time.time()
                        write_json(args.run/'status.json',stats)
                    self.send(200,result)
            except (BrokenPipeError,ConnectionResetError):pass
            except Exception as exc:
                print('PAIR_TARGET_ERROR '+type(exc).__name__+': '+str(exc)[:300],flush=True)
                self.send(500,{'error':type(exc).__name__+': '+str(exc)[:300]})

    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    write_json(args.run/'status.json',stats);print('PAIR_TARGET_READY '+json.dumps(health),flush=True)
    try:server.serve_forever(poll_interval=.5)
    finally:
        server.server_close();stats.update(state='stopped',updated_epoch=time.time());write_json(args.run/'status.json',stats)


if __name__=='__main__':main()
