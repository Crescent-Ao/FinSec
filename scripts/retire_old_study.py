"""Retire the old parameter study at verified checkpoints for the new full run."""
import fcntl
import json
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.tune_training_capacity import read,save,now,identity,stop_owned,ready_checkpoint


def main():
    run=Path(sys.argv[1]);campaign=Path((ROOT/'reports/latest_parameter_study.txt').read_text().strip())
    work=Path((ROOT/'reports/latest_acceleration_run.txt').read_text().strip())
    lock=(campaign/'manager.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    registry=read(campaign/'registry.json');state=read(work/'scheduler_status.json')
    result=read(run/'old_study_retirement.json') if (run/'old_study_retirement.json').exists() else {'created_utc':now(),'trials':{}}
    save(campaign/'RETIRED.json',{'new_run':str(run),'reason':'User selected one full-corpus three-GPU DDP run; old experiments are no longer scheduled.','utc':now()})
    for trial in sorted(registry['trials'],key=lambda t:t['id']!='rank_low'):
        name=trial['id'];old=Path(trial['run'])
        if name in result['trials']:continue
        if name in state['jobs'] and identity(state['jobs'][name]['pid']):
            target=1750 if name=='rank_low' else 2000
            deadline=time.monotonic()+900;checkpoint=None
            while checkpoint is None and time.monotonic()<deadline:
                checkpoint=ready_checkpoint(old,target)
                if checkpoint is None:time.sleep(5)
            if checkpoint is None:raise RuntimeError('No completed retirement checkpoint for '+name)
            removed=stop_owned(state['jobs'][name]['pid'],str(old))
        else:
            checkpoint=Path(read(old/'acceleration.json')['checkpoint']);removed=[]
        before=read(old/'status.json');save(old/'before_retirement_status.json',before)
        before.update(phase='retired',updated_utc=now(),retired_for=str(run),retained_checkpoint=str(checkpoint))
        save(old/'status.json',before)
        registry['workers'][name]={'status':'retired','pid':None,'checkpoint':str(checkpoint),'new_run':str(run)}
        if name in state['jobs']:state['jobs'][name].update(status='retired',checkpoint=str(checkpoint))
        result['trials'][name]={'checkpoint':str(checkpoint),'stopped_pids':removed,'retired_utc':now()}
        save(run/'old_study_retirement.json',result);save(campaign/'registry.json',registry);save(work/'scheduler_status.json',state)
    result['status']='completed';save(run/'old_study_retirement.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
