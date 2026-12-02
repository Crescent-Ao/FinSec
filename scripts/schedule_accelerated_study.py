"""Run control and low-LR on a two-GPU lane; rank8 on the third GPU."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.parameter_study_report import render
PYTHON=ROOT/'.venv-eval/bin/python'


def save(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temporary.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('campaign',type=Path);p.add_argument('work',type=Path)
    p.add_argument('--ddp-micro',type=int,default=2);p.add_argument('--single-micro',type=int,default=4);a=p.parse_args()
    campaign=a.campaign.resolve();work=a.work.resolve();lock=(campaign/'manager.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (campaign/'RETIRED.json').exists():raise RuntimeError('This study was retired; follow RETIRED.json for the active full-data run')
    registry_path=campaign/'registry.json';registry=json.loads(registry_path.read_text());checkpoints=json.loads((work/'resume_checkpoints.json').read_text())
    for report in ('fast_kernel_validation.json','fused_kernel_validation.json','ddp_resume_sampler_validation.json'):
        if not (ROOT/'reports'/report).exists():raise RuntimeError('Missing correctness validation: '+report)
    ddp_probe=work/('stress_ddp_b'+str(a.ddp_micro)+'_liger')/'metrics.json'
    single_probe=work/('stress_single_b'+str(a.single_micro)+'_liger')/'metrics.json'
    if not ddp_probe.exists() or not single_probe.exists():raise RuntimeError('Matching 4K stress probes required before full training')
    assert json.loads(ddp_probe.read_text())['gradient_and_weight_sync']=='verified'
    jobs={};owned={}
    for t in registry['trials']:
        name=t['id'];run=Path(t['run']);gpus=[1] if name=='rank_low' else [0,2]
        micro=a.single_micro if name=='rank_low' else a.ddp_micro
        spec={'gpus':gpus,'micro_batch':micro,'global_batch':16,'checkpoint':checkpoints[name],
              'switch_step':1500,'kernel_environment':str(ROOT/'.venv-train-fast'),
              'stress_validation':str(single_probe if name=='rank_low' else ddp_probe)}
        spec_path=run/'acceleration.json'
        if spec_path.exists():assert json.loads(spec_path.read_text())==spec
        else:save(spec_path,spec)
        jobs[name]={'trial':t,'spec':spec,'spec_path':spec_path}
    state_path=work/'scheduler_status.json';state=json.loads(state_path.read_text()) if state_path.exists() else {'jobs':{}}
    state['scheduler_pid']=os.getpid()
    if 'lr_low' not in state['jobs']:
        registry['workers']['lr_low']={'status':'queued_acceleration','pid':None,
            'dependency':'control training and post-training evaluation complete','checkpoint':checkpoints['lr_low']}
    def launch(name):
        if name in state['jobs']:return
        job=jobs[name];t=job['trial'];run=Path(t['run']);gpu=1 if name=='rank_low' else 2
        command=[str(PYTHON),str(ROOT/'scripts/run_full_finance.py'),'--run',str(run),'--gpu',str(gpu),
                 '--result-prefix','full_finance' if name=='control' else 'study_'+name,'--acceleration',str(job['spec_path'])]
        params=run/'training_parameters.json'
        if params.exists():command+=['--training-parameters',str(params)]
        with (run/'accelerated_driver.log').open('a') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                                   env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        owned[name]=child;entry={'pid':child.pid,'status':'running','command':command,'started_utc':datetime.now(timezone.utc).isoformat()}
        state['jobs'][name]=entry;registry['workers'][name]=entry
        save(registry_path,registry);save(state_path,state)
    launch('control');launch('rank_low')
    while True:
        for name,entry in state['jobs'].items():
            if entry['status']!='running':continue
            if name in owned:
                code=owned[name].poll()
                if code is None:continue
                entry.update(status='passed' if code==0 else 'failed',returncode=code)
            else:
                try:alive=Path('/proc/'+str(entry['pid'])+'/stat').read_text().split()[2] not in ('Z','X')
                except FileNotFoundError:alive=False
                if alive:continue
                s=json.loads((Path(jobs[name]['trial']['run'])/'status.json').read_text())
                entry['status']='passed' if s['phase']=='completed' else 'failed'
            registry['workers'][name]=entry
        if state['jobs'].get('control',{}).get('status') in ('passed','failed'):launch('lr_low')
        result,markdown=render(registry)
        save(campaign/'report.json',result);(campaign/'report.md').write_text(markdown)
        save(ROOT/'reports/parameter_study_report.json',result);(ROOT/'reports/parameter_study_report.md').write_text(markdown)
        state['updated_utc']=datetime.now(timezone.utc).isoformat();save(state_path,state);save(registry_path,registry)
        if all(n in state['jobs'] and state['jobs'][n]['status']!='running' for n in jobs):break
        time.sleep(30)


if __name__=='__main__':main()
