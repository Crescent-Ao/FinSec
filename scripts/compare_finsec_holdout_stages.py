"""Evaluate historical safety checkpoints on the same 305 financial multiple-choice questions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import Backend, append, bind, digest, fingerprint, model_identity, rows, write_json
from scripts.prepare_finance_choice_replay import HOLDOUT, INSTRUCTION
from scripts.evaluate_finsec_gate import HISTORY, STAGES

def main(out,stage):
    spec=json.loads((HISTORY/'agent_described_4096_20261109_v7'/stage/'spec.json').read_text())
    model_id=model_identity(spec)
    if model_id!=STAGES[stage]['fineval_HF']['model_identity']:raise ValueError('Wrong stage checkpoint')
    file=HOLDOUT/'mcq.jsonl';sha=digest(file)
    if sha!=json.loads((HOLDOUT/'manifest.json').read_text())['dataset_sha256']['mcq']:raise ValueError('Holdout changed')
    cohort=rows(file);folder=out/'local_finance_stages'/stage
    tag=bind(folder,{'model':model_id,'data':sha,'method':'fixed-305-option-logits-v1'})
    path=folder/'predictions.jsonl';cached=rows(path) if path.exists() else []
    done={r['id']:r for r in cached};ids={fingerprint([r['dataset'],r['id']]) for r in cohort}
    if len(done)!=len(cached) or not done.keys()<=ids or any(r['fingerprint']!=tag for r in cached):raise ValueError('Stale records')
    backend=Backend(spec);counts=Counter()
    for r in cohort:
        key=fingerprint([r['dataset'],r['id']])
        if key not in done:
            value,_=backend.options(INSTRUCTION+r['prompt'])
            record={'id':key,'prediction':value,'fingerprint':tag}
            append(path,record);done[key]=record
        counts[r['dataset']]+=int(done[key]['prediction']==r['answer'])
    summary={'correct':sum(counts.values()),'n':len(cohort),'by_source':counts,'model':model_id}
    write_json(folder/'summary.json',summary);print(stage,summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('stage',choices=['original_safety_sft','dpo557','selected_safety_sft41'])
    a=p.parse_args();main(a.run,a.stage)
