"""Use disposable 4K probes to maximize useful A100 memory under 75 GiB."""
import fcntl
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.tune_training_capacity import read,save,now,stop_owned


def main():
    run=Path(sys.argv[1]).resolve()
    status=read(run/'status.json')
    if (run/'memory_tuning.json').exists():
        save(run/'memory_tuning_previous.json',read(run/'memory_tuning.json'))
    save(run/'before_memory_tuning_status.json',status)
    stop_owned(status['driver_pid'],str(run))
    status.update(phase='memory_tuning',updated_utc=now())
    save(run/'status.json',status)
    lock=(run/'driver.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'status':'probing','started_utc':now(),'method':'bf16_lora','memory_limit_GiB':75,'probes':[]}
    selected={'micro_batch':12,'retained_layers':0,
              'validation_metrics':[str(run/'a100_bf16_4k_uniform/metrics.json'),str(run/'a100_bf16_4k_mixed/metrics.json')]}
    def probe(micro,retained,mixed=False):
        name=f'memory_b{micro}_retain{retained}_'+('mixed' if mixed else 'uniform')
        directory=run/name
        command=[str(ROOT/'.venv-eval/bin/python'),str(ROOT/'scripts/benchmark_training.py'),str(run),
                 '--name',name,'--gpus','0','--micro',str(micro),'--global-batch','24',
                 '--stress','--liger','--no-quantization','--retain-activation-layers',str(retained)]
        if mixed:command+=['--stress-file',str(run/'stress_mixed.jsonl')]
        if (directory/'exit_code.txt').exists():
            code=int((directory/'exit_code.txt').read_text())
        else:
            if directory.exists():
                directory.rename(run/(name+'_interrupted_'+str(os.getpid())))
            code=subprocess.run(command,cwd=ROOT).returncode
        result={'name':name,'returncode':code,'micro_batch':micro,'retained_layers':retained}
        if code:
            log=(directory/'run.log').read_text(errors='replace')
            if 'out of memory' not in log.lower():raise RuntimeError('Non-capacity probe failure: '+name)
            result.update(safe=False,reason='CUDA out of memory')
        else:
            metrics=read(directory/'metrics.json')
            result['peak_reserved_GiB']=max(row['peak_reserved_GiB'] for row in metrics['ranks'])
            result['second_update_seconds']=metrics['step_seconds'][-1]
            result['safe']=result['peak_reserved_GiB']<=75
            if retained:
                baseline_name='a100_bf16_4k_mixed' if mixed else 'a100_bf16_4k_uniform'
                def first_loss(folder):
                    log=next((folder/'training').glob('*/logging.jsonl'))
                    return next(json.loads(line)['loss'] for line in log.read_text().splitlines() if '"loss"' in line)
                original_loss=first_loss(run/baseline_name)
                candidate_loss=first_loss(directory)
                result['first_loss_difference']=candidate_loss-original_loss
                if (micro==12 or not mixed) and not math.isclose(candidate_loss,original_loss,rel_tol=.002,abs_tol=.0001):
                    raise RuntimeError('Activation retention changed the reference first-update loss: '+name)
        state['probes'].append(result);save(run/'memory_tuning.json',state)
        return result,directory/'metrics.json'
    try:
        result,uniform=probe(24,0)
        if result['safe']:
            mixed_result,mixed=probe(24,0,True)
            if mixed_result['safe']:
                selected={'micro_batch':24,'retained_layers':0,'validation_metrics':[str(uniform),str(mixed)]}
        if selected['micro_batch']==12:
            lower=0
            upper=32
            retained=4
            while upper-lower>1:
                result,uniform=probe(12,retained)
                mixed_result=None
                if result['safe']:
                    mixed_result,mixed=probe(12,retained,True)
                if result['safe'] and mixed_result['safe']:
                    selected={'micro_batch':12,'retained_layers':retained,'validation_metrics':[str(uniform),str(mixed)]}
                    lower=retained
                    if max(result['peak_reserved_GiB'],mixed_result['peak_reserved_GiB'])>=72:break
                else:
                    upper=retained
                retained=(lower+upper)//2 if upper<32 else min(lower+4,31)
            selected_peak=max(max(row['peak_reserved_GiB'] for row in read(Path(path))['ranks'])
                              for path in selected['validation_metrics'])
            if selected_peak<72:
                baseline_seconds=read(run/'a100_bf16_4k_mixed/metrics.json')['step_seconds'][-1]
                for micro,retained in ((8,3),(6,5)):
                    result,uniform=probe(micro,retained)
                    if not result['safe']:continue
                    mixed_result,mixed=probe(micro,retained,True)
                    if not mixed_result['safe']:continue
                    peak=max(result['peak_reserved_GiB'],mixed_result['peak_reserved_GiB'])
                    if peak>selected_peak and mixed_result['second_update_seconds']<=baseline_seconds*1.05:
                        selected={'micro_batch':micro,'retained_layers':retained,'validation_metrics':[str(uniform),str(mixed)]}
                        selected_peak=peak
                    if selected_peak>=72:break
        state.update(status='completed',selected=selected,ended_utc=now())
    except BaseException as error:
        state.update(status='failed',error=str(error),selected=selected)
        raise
    finally:
        # Recover the validated baseline if an unexpected probe error occurs.
        if state['status']=='failed':
            state['status']='completed_with_probe_error'
            save(run/'memory_tuning_error.json',state)
            state=dict(state,status='completed')
        save(run/'memory_tuning.json',state)
        fcntl.flock(lock,fcntl.LOCK_UN)
        with (run/'driver.log').open('a') as log:
            child=subprocess.Popen([str(ROOT/'.venv-eval/bin/python'),str(ROOT/'scripts/run_a100_continuation.py'),
                                    str(run),'--method','bf16_lora'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                    start_new_session=True,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
        (run/'driver.pid').write_text(str(child.pid)+'\n')


if __name__=='__main__':main()
