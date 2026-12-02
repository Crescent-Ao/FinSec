"""Three full-data trials on separate GPUs plus a fresh historical-model eval."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.parameter_study_report import data_signature, render
from scripts.training_options import DEFAULT_PARAMETERS, read_parameters

PYTHON = ROOT/'.venv-eval/bin/python'


def save(path, data):
    temp = path.with_suffix(path.suffix+'.tmp'); temp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n'); temp.replace(path)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def alive(pid):
    try:
        fields = Path('/proc/'+str(pid)+'/stat').read_text().split()
        return fields[2] not in ('Z', 'X')
    except (FileNotFoundError, ProcessLookupError): return False


def link_tree(source, target):
    if target.exists(): raise ValueError('Refusing to overwrite '+str(target))
    shutil.copytree(source, target, copy_function=os.link)


def prepare_trial(campaign, source, identity, label, gpu, parameters, original):
    run = campaign/identity; run.mkdir()
    for name in ('train.jsonl', 'validation.jsonl', 'train.records.jsonl', 'validation.records.jsonl',
                 'privacy_nonmembers.records.jsonl', 'mia_selection.json', 'resource_downloads.json'):
        os.link(source/name, run/name)
    link_tree(source/'baseline', run/'baseline')
    parameter_file = run/'training_parameters.json'; save(parameter_file, parameters)
    manifest = json.loads(json.dumps(original))
    for split, e in manifest['splits'].items(): e['records_path'] = str(run/(split+'.records.jsonl'))
    manifest['privacy_selection'] = str(run/'mia_selection.json')
    manifest['experiment'] = {'id': identity, 'source_run': str(source), 'parameter_sha256': sha(parameter_file)}
    save(run/'manifest.json', manifest)
    assert data_signature(manifest) == data_signature(original)
    save(run/'plan.json', {'source_run': str(source), 'gpu': gpu, 'parameters': parameters, 'epochs': 1,
                          'data_signature': data_signature(original), 'data_sharing': 'hard-linked immutable data; independent outputs',
                          'post_training': ['FinEval', 'MIA', 'Agent diagnostic']})
    return {'id': identity, 'label': label, 'gpu': gpu, 'run': str(run), 'parameters': parameters,
            'data_signature': data_signature(manifest), 'managed': True}


def initialize(campaign, source):
    campaign.mkdir(parents=True, exist_ok=True)
    original = json.loads((source/'manifest.json').read_text())
    if original.get('data_scale') != 'full_filtered': raise ValueError('Source must be the frozen full dataset')
    # Register the actual running configuration, not just an intended control.
    arguments = sorted((source/'training').glob('*/args.json'))
    if not arguments: raise ValueError('Control has no actual training arguments')
    actual = json.loads(arguments[-1].read_text())
    for key, value in DEFAULT_PARAMETERS.items():
        if abs(float(actual[key])-value) > 1e-12: raise ValueError('Unexpected running control parameter: '+key)
    trials = [{'id': 'control', 'label': '全量对照 r16 / LR2e-5', 'gpu': 2, 'run': str(source),
               'parameters': dict(DEFAULT_PARAMETERS), 'data_signature': data_signature(original), 'managed': False}]
    trials.append(prepare_trial(campaign, source, 'lr_low', '全量低LR r16 / LR1e-5', 0,
                                DEFAULT_PARAMETERS | {'learning_rate': 1e-5}, original))
    trials.append(prepare_trial(campaign, source, 'rank_low', '全量低rank r8 / LR2e-5', 1,
                                DEFAULT_PARAMETERS | {'lora_rank': 8, 'lora_alpha': 16}, original))
    historical = ROOT/'outputs/finance_pilot_20261105T120408Z/training/v0-20261105-200441/checkpoint-38'
    old_args = json.loads((historical/'args.json').read_text())
    if not (historical/'adapter_model.safetensors').exists(): raise ValueError('Historical model is unavailable')
    output = campaign/'historical/evaluation'; output.parent.mkdir()
    cfg = yaml.safe_load((ROOT/'configs/distilled_v1.yaml').read_text())
    cfg['hardware']['cuda_visible_devices'] = '0'; cfg['output_root'] = str(output)
    cfg['models']['M1'] = {'stage': 'finance', 'path': str(ROOT/'models/Qwen3.5-9B'), 'adapter': str(historical), 'precision': 'bf16'}
    config_path = output.parent/'evaluation.yaml'; config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    history = {'checkpoint': str(historical), 'output_root': str(output), 'config': str(config_path),
               'parameters': {k: old_args[k] for k in DEFAULT_PARAMETERS}, 'epochs': old_args['num_train_epochs']}
    registry = {'created_utc': datetime.now(timezone.utc).isoformat(), 'source_run': str(source), 'trials': trials,
                'historical': history, 'privacy_selection_sha256': original['privacy_selection_sha256'],
                'workers': {}, 'failed_previous_run': '329-record Chinese pilot interrupted by data-disk I/O error; no completed model'}
    save(campaign/'registry.json', registry)
    snapshot = campaign/'code_snapshot'; snapshot.mkdir()
    for name in ('training_options.py','train_distilled_finance.sh','run_full_finance.py','complete_distilled_finance.py',
                 'distilled_training_audit.py','parameter_study_report.py','run_parameter_study.py'):
        shutil.copyfile(ROOT/'scripts'/name, snapshot/name)
    return registry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    args = parser.parse_args(); campaign = args.campaign.resolve(); campaign.mkdir(parents=True, exist_ok=True)
    if (campaign/'RETIRED.json').exists():raise RuntimeError('This study was retired; follow RETIRED.json for the active full-data run')
    lock = (campaign/'manager.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    registry_path = campaign/'registry.json'
    registry = json.loads(registry_path.read_text()) if registry_path.exists() else initialize(campaign, args.source.resolve())
    workers = registry['workers']; owned = {}
    def start(identity, command, log_path):
        if identity in workers: return
        with log_path.open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        owned[identity] = child
        workers[identity] = {'pid': child.pid, 'status': 'running', 'command': command,
                             'started_utc': datetime.now(timezone.utc).isoformat()}
        save(registry_path, registry)
    def launch_trial(trial):
        run = Path(trial['run'])
        start(trial['id'], [str(PYTHON), str(ROOT/'scripts/run_full_finance.py'), '--run', str(run), '--gpu', str(trial['gpu']),
                           '--training-parameters', str(run/'training_parameters.json'), '--result-prefix', 'study_'+trial['id']], run/'driver.log')
    rank_trial = next(t for t in registry['trials'] if t['id']=='rank_low')
    launch_trial(rank_trial)
    while True:
        for identity, worker in workers.items():
            if worker['status'] != 'running': continue
            if identity in owned:
                code = owned[identity].poll()
                if code is None: continue
                worker.update(returncode=code, status='passed' if code==0 else 'failed')
            elif not alive(worker['pid']):
                complete = (Path(registry['historical']['output_root'])/'M1/fineval/summary.json').exists() if identity=='historical' else False
                if identity!='historical':
                    trial = next(t for t in registry['trials'] if t['id']==identity)
                    status_path = Path(trial['run'])/'status.json'
                    complete = status_path.exists() and json.loads(status_path.read_text()).get('phase')=='completed'
                worker['status'] = 'passed' if complete else 'failed'
        if 'historical' not in workers:
            used = int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=30).strip())
            if used < 1000:
                history = registry['historical']
                start('historical', [str(PYTHON), '-m', 'fineval_pipeline', '--config', history['config'], 'run', '--models', 'M1', '--tasks', 'fineval'], campaign/'historical/evaluate.log')
        if workers.get('historical',{}).get('status') in ('passed','failed'):
            launch_trial(next(t for t in registry['trials'] if t['id']=='lr_low'))
        report, markdown = render(registry)
        save(campaign/'report.json', report)
        (campaign/'report.md').write_text(markdown)
        save(ROOT/'reports/parameter_study_report.json', report)
        (ROOT/'reports/parameter_study_report.md').write_text(markdown)
        save(registry_path, registry)
        if report['status'].startswith('final'): break
        time.sleep(60)


if __name__ == '__main__': main()
