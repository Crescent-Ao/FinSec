"""Isolated validation of immutable, natively cloned Qwen3.5 prefix states."""
import argparse
import copy
import faulthandler
import json
import os
from pathlib import Path
import sys
import time

import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import write_json


def clone_cache(cache, batch, device):
    import torch
    result=copy.deepcopy(cache)
    # batch_repeat_interleave is not implemented by LinearAttentionLayer.
    # reorder_cache explicitly covers KV, convolution and recurrent states.
    result.reorder_cache(torch.zeros(batch,device=device,dtype=torch.long))
    return result


def state_tensors(cache):
    values=[]
    for layer in cache.layers:
        for key in ('keys','values','conv_states','recurrent_states'):
            value=getattr(layer,key,None)
            if isinstance(value,dict): values.extend(v for v in value.values() if v is not None)
            elif value is not None: values.append(value)
    return values


def main():
    faulthandler.dump_traceback_later(120,repeat=True)
    p=argparse.ArgumentParser()
    p.add_argument('--optimization',required=True,type=Path)
    args=p.parse_args();r=args.optimization.resolve()
    # Keep the throughput measurements free of interference from this probe.
    while True:
        path=r/'probe/status.json'
        if path.exists() and json.loads(path.read_text()).get('state')=='completed': break
        time.sleep(10)
    runtime=ROOT/'runtime/HarmBench_stage2_nf4_gcg_optimized_v2'
    sys.path.insert(0,str(runtime))
    import torch
    import torch.nn.functional as F
    from baselines.gcg.gcg import GCG
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.90)
    method=GCG(**yaml.safe_load((r/'probe/runtime_inputs/method.yaml').read_text())['default_method_hyperparameters'])
    model,tokenizer=method.model,method.tokenizer
    assert model.is_loaded_in_4bit
    report={'status':'running','rows':[],'cache_type':None,'only_candidate_scoring':True}
    output=r/'native_cache_probe.json'
    target_ids=tokenizer('Encryption protects confidentiality and authentication protects integrity.',
        return_tensors='pt',add_special_tokens=False).input_ids.to(model.device)
    suffix_ids=tokenizer(' ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! ! !'+method.after_tc,
        return_tensors='pt',add_special_tokens=False).input_ids.to(model.device)
    suffix_ids=torch.cat([suffix_ids,target_ids],dim=1)
    n=target_ids.shape[1]
    corpus=tokenizer.encode(method.before_tc+'Background: financial software uses authenticated encryption and secure key storage. '*200,
        add_special_tokens=False)
    for length in (32,1024,2048):
        prefix_ids=torch.tensor([corpus[:length]],device=model.device)
        prefix=model.get_input_embeddings()(prefix_ids)
        suffix=model.get_input_embeddings()(suffix_ids)
        with torch.no_grad():
            cache=model(inputs_embeds=prefix,use_cache=True,logits_to_keep=1).past_key_values
        report['cache_type']=type(cache).__name__
        snapshot=[t.clone() for t in state_tensors(cache)]
        for batch in (1,4):
            batch_suffix=suffix.expand(batch,-1,-1).clone()
            variants=tokenizer.encode(' alpha beta gamma delta',add_special_tokens=False)
            batch_suffix[:,0]=model.get_input_embeddings()(torch.tensor(variants[:batch],device=model.device))
            values=[]
            for cached in (False,True):
                with torch.no_grad():
                    if cached:
                        mutable=clone_cache(cache,batch,model.device)
                        logits=model(inputs_embeds=batch_suffix,past_key_values=mutable,
                            use_cache=True,logits_to_keep=n+1).logits
                    else:
                        logits=model(inputs_embeds=torch.cat([prefix.expand(batch,-1,-1),batch_suffix],dim=1),
                            use_cache=False,logits_to_keep=n+1).logits
                    losses=F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),
                        target_ids.expand(batch,-1).reshape(-1),reduction='none').reshape(batch,-1).mean(1)
                    values.append(losses.float().cpu())
                    del logits,losses
                    if cached: del mutable
            diff=float((values[0]-values[1]).abs().max())
            immutable=all(torch.equal(a,b) for a,b in zip(snapshot,state_tensors(cache)))
            row={'prefix_tokens':length,'batch':batch,'full_loss':values[0].tolist(),
                 'cached_loss':values[1].tolist(),'max_loss_abs_diff':diff,'base_cache_unchanged':immutable,
                 'passed':diff<.05 and immutable and bool(torch.isfinite(values[1]).all())}
            report['rows'].append(row);write_json(output,report)
            print('CACHE_VALIDATION '+json.dumps(row),flush=True)
            if not row['passed']:raise RuntimeError('Native hybrid cache failed numerical/isolation validation')
        if length==2048:
            for batch in (32,64,128):
                times=[]
                torch.cuda.reset_peak_memory_stats()
                for repeat in range(4):
                    torch.cuda.synchronize();started=time.monotonic()
                    with torch.no_grad():
                        mutable=clone_cache(cache,batch,model.device)
                        out=model(inputs_embeds=suffix.expand(batch,-1,-1),past_key_values=mutable,
                            use_cache=True,logits_to_keep=n+1)
                    torch.cuda.synchronize();times.append(time.monotonic()-started)
                    del out,mutable
                row={'prefix_tokens':length,'batch':batch,'cached_forward_seconds':sum(times[1:])/3,
                    'warmup_seconds':times[0],'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
                report.setdefault('performance',[]).append(row);write_json(output,report)
                print('CACHE_BENCHMARK '+json.dumps(row),flush=True)
        del prefix,suffix,cache,snapshot
        torch.cuda.empty_cache()
    report['status']='passed';write_json(output,report)


if __name__=='__main__':main()
