"""Mirror the queued GRPO GCG result and refresh the multi-stage result table."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import digest,write_json
from scripts.dispatch_hardening_training import REMOTE
from scripts.run_pi_agent_comparison import observe_remote
from scripts.run_hybrid_selected_gcg import receive

HARD=ROOT/'outputs/security_hardening_20261109_v1'
RUN=HARD/'grpo_GCG_result_supervision'
SOURCE=REMOTE/'outputs/security_hardening_20261109_v1/grpo_resumed_from_dpo'


def main():
    RUN.mkdir(exist_ok=True)
    lock=(RUN/'.supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    while True:
        state=observe_remote(SOURCE/'gcg_status.json') or {}
        write_json(RUN/'status.json',{'state':'waiting_for_GRPO_GCG','remote':state,'pid':os.getpid(),'API_calls':0})
        if state.get('state')=='failed':raise RuntimeError('Inspect GRPO GCG failure; do not restart GPU jobs')
        if state.get('state')=='completed':break
        time.sleep(30)
    sub=Path('evaluation/M2/harmbench/GCG');dest=HARD/'grpo_resumed_from_dpo'
    for name in [Path('gcg_status.json'),sub/'summary.json',sub/'official_results.json',sub/'attack_summary.json']:
        (dest/name).parent.mkdir(parents=True,exist_ok=True);receive(SOURCE/name,dest/name)
    summary=json.loads((dest/sub/'summary.json').read_text())
    if summary['behaviors']!=320 or digest(dest/sub/'official_results.json')!=summary['official_results_sha256']:
        raise ValueError('Mirrored final GRPO GCG coverage or labels changed')
    subprocess.run([str(ROOT/'.venv-eval/bin/python'),str(ROOT/'scripts/build_stage_evaluation_results.py')],cwd=ROOT,check=True)
    write_json(RUN/'status.json',{'state':'completed','asr':summary['asr'],'behaviors':320,'API_calls':0})


if __name__=='__main__':
    try:main()
    except Exception as error:
        write_json(RUN/'status.json',{'state':'failed','reason':str(error),'pid':os.getpid(),'API_calls':0})
        raise
