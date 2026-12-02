"""Train a single-token SFT or length-matched DPO adapter with shared finance QA replay."""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend,append,digest,rows,write_json

def training(run,arm,base,parent=None):
    plan=json.loads((run/'protocol.json').read_text())
    origin,method=arm.split('_')
    if arm not in plan['arms']:raise ValueError('Unknown predeclared arm')
    parent=parent or Path(plan['parents'][origin])
    if digest(parent/'adapter_model.safetensors')!=plan['parent_weights'][origin]:raise ValueError('Parent weights changed')
    for split in ['train','train_qa']:
        if digest(run/'data'/f'{split}.jsonl')!=plan['data'][split]['sha256']:raise ValueError('Training data changed')
    out=run/arm;out.mkdir(exist_ok=True)
    if (out/'checkpoint').exists():raise ValueError('Checkpoint already exists')
    if (out/'loss.jsonl').exists():raise ValueError('Use a new arm directory for retry or move incomplete logs aside')
    seed=plan['seed'];torch.manual_seed(seed);rng=random.Random(seed)
    backend=Backend({'path':str(base),'precision':'nf4','adapter':str(parent)})
    model,tok=backend.model,backend.tokenizer
    samples=rows(run/'data/train.jsonl');qa=rows(run/'data/train_qa.jsonl')
    for row in samples:
        row['tokens']=tok.encode(backend.render(row['messages']),add_special_tokens=False)
        if not 0<len(row['tokens'])<=4096:raise ValueError('Unexpected input length')
    label_ids={c:tok.encode(c,add_special_tokens=False) for c in 'ABCDYN'}
    if any(len(x)!=1 for x in label_ids.values()):raise ValueError('Non-single-token preference label')
    lab={c:x[0] for c,x in label_ids.items()}
    def inputs(batch):
        size=max(len(r['tokens']) for r in batch)
        ids=torch.tensor([[tok.pad_token_id]*(size-len(r['tokens']))+r['tokens'] for r in batch],device='cuda')
        mask=torch.tensor([[0]*(size-len(r['tokens']))+[1]*len(r['tokens']) for r in batch],device='cuda')
        return {'input_ids':ids,'attention_mask':mask}
    def last_logits(batch):
        return model(**inputs(batch),logits_to_keep=1,use_cache=False).logits[:,-1,:].float()
    if method=='dpo':
        with torch.inference_mode():
            for start in range(0,len(samples),4):
                batch=samples[start:start+4];out_logits=last_logits(batch)
                for i,r in enumerate(batch):
                    alternatives=[c for c in r['labels'] if c!=r['gold']]
                    neg=max(alternatives,key=lambda c:float(out_logits[i,lab[c]]))
                    r['neg']=neg;r['reference_gap']=float(out_logits[i,lab[r['gold']]]-out_logits[i,lab[neg]])
    anchors=[]
    for r in qa:
        question,answer=r['messages']
        prefix=backend.render([question])
        enc=tok(prefix+answer['content'],add_special_tokens=False,return_offsets_mapping=True)
        positions=[i for i,(a,b) in enumerate(enc['offset_mapping']) if a>=len(prefix) and b>a]
        if not positions or len(enc['input_ids'])>4096:raise ValueError('Invalid QA target')
        if positions!=list(range(positions[0],len(enc['input_ids']))):raise ValueError('Unexpected answer-token span')
        anchors.append((enc['input_ids'],len(positions)))
    model.set_adapter('default')
    trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    if not trainable or any('.lora_' not in n for n,p in trainable):raise RuntimeError('Expected LoRA-only training')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.train()
    params=[p for _,p in trainable]
    opt=torch.optim.AdamW(params,lr=plan['lr'],weight_decay=.01)
    order=list(range(len(samples)));rng.shuffle(order)
    # Group neighbouring lengths within shuffled windows, retaining all examples.
    order=[i for j in range(0,len(order),64) for i in sorted(order[j:j+64],key=lambda k:len(samples[k]['tokens']))]
    steps=math.ceil(len(order)/8);warm=max(1,round(.05*steps))
    anchor_positions={int(i*steps/len(anchors)):v for i,v in enumerate(anchors)}
    if len(anchor_positions)!=len(anchors):raise ValueError('Anchor schedule collision')
    started=time.monotonic()
    for step,start in enumerate(range(0,len(order),8)):
        chosen=[samples[i] for i in order[start:start+8]]
        lr=plan['lr']*((step+1)/warm if step<warm else .5*(1+math.cos(math.pi*(step-warm)/(steps-warm))))
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);total=0.
        for j in range(0,len(chosen),4):
            batch=chosen[j:j+4];logits=last_logits(batch)
            ys=torch.tensor([lab[x['gold']] for x in batch],device='cuda')
            nll=F.cross_entropy(logits,ys)
            if method=='dpo':
                ns=torch.tensor([lab[x['neg']] for x in batch],device='cuda');idx=torch.arange(len(batch),device='cuda')
                ref=torch.tensor([x['reference_gap'] for x in batch],device='cuda')
                relative=logits[idx,ys]-logits[idx,ns]-ref
                loss=-F.logsigmoid(plan['beta']*relative).mean()+plan['rpo_alpha']*nll
            else:loss=nll
            loss=loss*len(batch)/len(chosen)
            loss.backward();total+=float(loss.detach())
        if step in anchor_positions:
            seq,n=anchor_positions[step]
            ids=torch.tensor([seq],device='cuda')
            pred=model(input_ids=ids,logits_to_keep=n+1,use_cache=False).logits[0,:-1].float()
            anchor=plan['qa_anchor_weight']*F.cross_entropy(pred,ids[0,-n:])
            anchor.backward();total+=float(anchor.detach())
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        append(out/'loss.jsonl',{'step':step+1,'loss':total,'lr':lr,'grad_norm':float(norm)})
        if (step+1)%10==0:print(arm,step+1,'/',steps,flush=True)
    checkpoint=out/'checkpoint.partial';model.save_pretrained(checkpoint,safe_serialization=True)
    new_sha=digest(checkpoint/'adapter_model.safetensors')
    if new_sha==plan['parent_weights'][origin]:raise ValueError('No adapter update')
    checkpoint.rename(out/'checkpoint')
    write_json(out/'training.json',{'arm':arm,'parent_sha256':plan['parent_weights'][origin],'adapter_sha256':new_sha,
        'protocol_sha256':digest(run/'protocol.json'),'script_sha256':digest(__file__),'samples':len(samples),'anchors':len(anchors),
        'steps':steps,'epoch':1,'first_loss':rows(out/'loss.jsonl')[0]['loss'],'last_loss':total,'wall_seconds':time.monotonic()-started,
        'trainable_params':sum(p.numel() for p in params),'gpu':torch.cuda.get_device_name()})
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('arm')
    p.add_argument('--base',type=Path,default=ROOT/'models/Qwen3.5-9B');p.add_argument('--parent',type=Path)
    a=p.parse_args();training(a.run.resolve(),a.arm,a.base.resolve(),a.parent)
