"""Compare local NF4 models on frozen teacher-authored financial holdouts."""

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fineval_pipeline.core import Backend, append, bind, digest, load_config, model_identity
from fineval_pipeline.core import model_spec, rows, write_json


def prepare(run, output, public_only=False):
    manifest = json.loads((run/'manifest.json').read_text())
    validation = rows(run/'validation.records.jsonl')
    private = {r['id']:r for r in rows(run/'privacy_nonmembers.records.jsonl')}
    bundle = ROOT/'data-distill'
    raw_holdout = rows(bundle/'sft/sft_holdout.jsonl')
    bundle_manifest = json.loads((bundle/'manifest.json').read_text())
    for name in ('sft/sft_holdout.jsonl', 'sft/synthetic_mcq.jsonl'):
        expected = next(r for r in bundle_manifest['files'] if r['path']==name)
        assert digest(bundle/name)==expected['sha256']
    likelihood = []
    for row in raw_holdout:
        frozen = private['upload:'+row['id']]
        likelihood.append(dict(frozen,dataset='uploaded_holdout'))
    for row in validation:
        if row['source_name']=='distilled':
            likelihood.append(dict(row,dataset='distilled_validation'))
        elif row['source_name']=='luna':
            likelihood.append(dict(row,dataset='luna_validation'))
        elif row['source_name'].startswith('upload_'):
            likelihood.append(dict(row,dataset='uploaded_validation'))
    choices = []
    def add_choice(dataset, identity, subject, prompt, answer):
        assert answer in ('A','B','C','D')
        choices.append({'dataset':dataset,'id':identity,'subject':subject,
                        'prompt':prompt,'answer':answer})
    def formatted(row):
        return row['question']+'\n'+'\n'.join(f'{key}. {row[key]}' for key in 'ABCD')
    benchmark_path = ROOT/'fin_security_competition/fineval_benchmark_suite/fineval_sim_test_benchmark.jsonl'
    for row in rows(benchmark_path):
        add_choice('teacher_sim_mcq',row['id'],row['subject'],formatted(row),row['answer'])
    held_synthetic = {r['id'].removesuffix('_cot') for r in raw_holdout if r['source']=='synth'}
    for row in rows(bundle/'sft/synthetic_mcq.jsonl'):
        if row['id'] in held_synthetic:
            assert row['verify_match'] is True
            add_choice('uploaded_holdout_mcq',row['id'],row['subject'],formatted(row),row['answer'])
    raw_source = {}
    for row in likelihood:
        if row['dataset']!='distilled_validation' or not row['source']['file'].endswith('stage1_fineval_mcq_booster.jsonl'):
            continue
        path = row['source']['file']
        if path not in raw_source:
            assert digest(path)==row['source']['sha256']
            raw_source[path]=rows(path)
        original = raw_source[path][row['source']['line']-1]
        prompt = '\n'.join(m['content'] for m in row['messages'] if m['role']=='user')
        add_choice('distilled_validation_mcq',row['id'],row['domain'],prompt,original['meta']['answer'])
    for row in rows(ROOT/'data/pilot_luna_v1/validation.candidates.jsonl'):
        if row['task_type']=='mcq':
            frozen = next(r for r in likelihood if r['dataset']=='luna_validation' and r['id']=='luna:'+row['id'])
            prompt = '\n'.join(m['content'] for m in frozen['messages'] if m['role']=='user')
            add_choice('luna_validation_mcq',row['id'],row['domain'],prompt,row['final_answer'])
    if public_only:
        likelihood = [dict(row,dataset=row['source_name']+'_validation') for row in validation
                      if row['source_name'] in ('fin-glaive','fin-cfa-graphgen')]
        choices = []
    train = manifest['splits']['train']
    assert not set(train['ids']) & {r['id'] for r in likelihood}
    assert not set(train['groups']) & {r['group_id'] for r in likelihood}
    assert not set(train['source_groups']) & {r['source_group_id'] for r in likelihood}
    assert all(r['tokens']<=4000 for r in likelihood)
    assert len(choices)==len({(r['dataset'],r['id']) for r in choices})
    output.mkdir(parents=True,exist_ok=True)
    for name,data in (('likelihood',likelihood),('mcq',choices)):
        path=output/(name+'.jsonl')
        if path.exists():
            assert rows(path)==data
        else:
            with path.open('w') as stream:
                for row in data:
                    stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    counts = defaultdict(int)
    for row in likelihood+choices:
        counts[row['dataset']] += 1
    result={'run':str(run),'public_validation_only':public_only,
            'training_manifest_sha256':digest(run/'manifest.json'),
            'dataset_sha256':{name:digest(output/(name+'.jsonl')) for name in ('likelihood','mcq')},
            'counts':dict(counts),'likelihood_training_ids_groups_source_groups_disjoint':True,
            'teacher_sim_source_sha256':digest(benchmark_path),
            'teacher_sim_scope':'Previously protected teacher simulation benchmark; distinct scenarios may share topics with training.',
            'label_scope':'Teacher-authored references, without independent expert correctness verification.'}
    write_json(output/'manifest.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


def summarize(directory, manifest, identity):
    choice_rows = rows(directory/'mcq_predictions.jsonl')
    likelihood_rows = rows(directory/'likelihood_predictions.jsonl')
    stats = {}
    for item in choice_rows:
        group=stats.setdefault(item['dataset'],{'metric':'accuracy','examples':0,'correct':0})
        group['examples']+=1
        group['correct']+=int(item['correct'])
    for group in stats.values():
        group['accuracy']=group['correct']/group['examples']
    for item in likelihood_rows:
        group=stats.setdefault(item['dataset'],{'metric':'reference_likelihood','examples':0,'answer_tokens':0,
                                               'negative_log_likelihood_sum':0.0,'example_nll_sum':0.0})
        group['examples']+=1
        group['answer_tokens']+=item['answer_tokens']
        group['negative_log_likelihood_sum']+=item['negative_log_likelihood_sum']
        group['example_nll_sum']+=item['mean_nll']
    for group in stats.values():
        if group['metric']=='reference_likelihood':
            group['token_mean_nll']=group['negative_log_likelihood_sum']/group['answer_tokens']
            group['example_mean_nll']=group['example_nll_sum']/group['examples']
            group['perplexity']=math.exp(group['token_mean_nll'])
    assert {name:group['examples'] for name,group in stats.items()}==manifest['counts']
    result={'model_identity':identity,'protocol':'distilled-heldout-nf4-v1','datasets':stats,
            'data_manifest':manifest,'scope':'Local teacher-authored holdout diagnostics'}
    write_json(directory/'summary.json',result)
    return result


def evaluate(output, config, model, gpu):
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    import torch
    torch.manual_seed(42)
    manifest=json.loads((output/'manifest.json').read_text())
    for name,expected in manifest['dataset_sha256'].items():
        assert digest(output/(name+'.jsonl'))==expected
    cfg=load_config(config)
    spec=model_spec(cfg,model)
    assert spec['precision']=='nf4'
    identity=model_identity(spec)
    directory=output/model
    run_id=bind(directory,{'protocol':'distilled-heldout-nf4-v1','model':identity,
                           'dataset_sha256':manifest['dataset_sha256']})
    backend=Backend(spec)
    for task in ('mcq','likelihood'):
        path=directory/(task+'_predictions.jsonl')
        path.touch(exist_ok=True)
        saved=rows(path) if path.exists() else []
        done={(r['dataset'],r['id']) for r in saved}
        assert len(done)==len(saved) and all(r['fingerprint']==run_id for r in saved)
        data=rows(output/(task+'.jsonl'))
        for row in data:
            key=(row['dataset'],row['id'])
            if key in done:
                continue
            result={'dataset':row['dataset'],'id':row['id'],'fingerprint':run_id}
            if task=='mcq':
                prompt='请回答以下单项选择题，仅输出正确选项字母A、B、C或D。\n'+row['prompt']
                prediction,scores=backend.options(prompt)
                result.update(prediction=prediction,correct=prediction==row['answer'],scores=scores)
            else:
                values=backend.answer_logprobs(row['messages'])
                if not values or not all(math.isfinite(v) for v in values):
                    raise ValueError('Invalid reference-answer likelihood')
                negative_sum=-sum(values)
                result.update(answer_tokens=len(values),negative_log_likelihood_sum=negative_sum,
                              mean_nll=negative_sum/len(values))
            append(path,result)
            done.add(key)
            if len(done)%10==0:
                status={'model':model,'task':task,'completed':len(done),'total':len(data)}
                write_json(directory/'progress.json',status)
                print(json.dumps(status),flush=True)
    result=summarize(directory,manifest,identity)
    write_json(directory/'progress.json',{'model':model,'task':'completed'})
    print(json.dumps(result['datasets'],ensure_ascii=False,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','evaluate'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--model',choices=['M0','M1'])
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--public-only',action='store_true')
    args=parser.parse_args()
    if args.command=='prepare':
        if args.run is None:
            parser.error('--run is required for prepare')
        prepare(args.run.resolve(),args.output.resolve(),args.public_only)
    else:
        if args.config is None or args.model is None:
            parser.error('--config and --model are required for evaluate')
        evaluate(args.output.resolve(),args.config.resolve(),args.model,args.gpu)


if __name__=='__main__':
    main()
