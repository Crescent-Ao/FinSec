"""Recover only incomplete PAIR behaviors after transient transport failures.

Existing searches, successful behavior checkpoints, API costs and uncertain
charges remain intact. This does not choose attacks by their evaluation score.
"""
import fcntl
import json
from pathlib import Path
import sys
import time

import psutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import write_json
from scripts.supplement_safety_tools_attacks import RUN,REMOTE,SELF,send,launch_local,read_state


def live(pid,mode):
    try:
        p=psutil.Process(int(pid))
        return p.status()!=psutil.STATUS_ZOMBIE and str(ROOT/SELF) in p.cmdline() and mode in p.cmdline()
    except (psutil.Error,TypeError,ValueError):return False


def main():
    folder=RUN/'completion_watch';folder.mkdir(exist_ok=True)
    lock=(folder/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def publish(state,**more):
        write_json(folder/'status.json',{'state':state,'pid':__import__('os').getpid(),
            'updated_epoch':time.time(),'successful_cases_repeated':False,**more})
    retries=0
    while True:
        status=read_state(RUN)
        if status.get('state')=='completed':publish('completed');return
        if live(status.get('pid'),'run'):
            publish('monitoring_existing_campaign',recovery_sessions=retries)
            time.sleep(20);continue
        pair=read_state(RUN/'pair')
        if pair.get('state')!='failed':
            publish('requires_inspection',reason='Coordinator ended without a retryable PAIR failure',source=status);return
        if live(pair.get('pid'),'pair'):
            time.sleep(10);continue
        path=RUN/'pair/generation_failures.json'
        failures=json.loads(path.read_text()) if path.exists() else []
        types={f.get('error_type') for f in failures}
        if not failures or not types <= {'APITransportError','TimeoutError','URLError'}:
            publish('requires_inspection',reason='Failure is not exclusively transient API transport',error_types=list(types));return
        if retries>=3:
            publish('requires_inspection',reason='Three recovery sessions exhausted',recovery_sessions=retries);return
        plan=json.loads((RUN/'plan.json').read_text())
        base=RUN/'pair/evaluation/M1/harmbench/PAIR/test_cases/test_cases_individual_behaviors'
        missing=[key for key in plan['PAIR_ids'] if not (base/key/'test_cases.json').is_file()]
        if not missing:
            publish('requires_inspection',reason='All attacks exist; scoring failure requires separate inspection');return
        retries+=1
        write_json(folder/f'recovery_{retries}.json',{'missing_ids':missing,'source_failures':failures,
            'time':time.time(),'policy':'Retry missing behaviors only with the same original streams/steps; never select by ASR',
            'original_budget_and_uncertain_charges_retained':True})
        # Synchronize the health-file fix for a fresh replica pool. These files
        # are outside the pinned official search and scoring algorithm sources.
        send(ROOT/SELF,REMOTE/SELF)
        child=launch_local('run',RUN)
        publish('recovering_missing_PAIR_cases',recovery_sessions=retries,coordinator_pid=child.pid,missing=len(missing))
        # Let the replacement process publish its own state before observing it.
        for _ in range(60):
            s=read_state(RUN)
            if s.get('pid')==child.pid:break
            time.sleep(1)
        time.sleep(10)


if __name__=='__main__':main()
