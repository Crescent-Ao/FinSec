"""Mirror six-stage MIA summaries and keep the unified experiment table current."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fineval_pipeline.core import write_json
from scripts.dispatch_hardening_training import REMOTE,remote
from scripts.run_hybrid_selected_gcg import receive

RUN=ROOT/'outputs/security_hardening_20261109_v1/all_stage_MIA'
SOURCE=REMOTE/'outputs/security_hardening_20261109_v1/all_stage_MIA'


def main():
    RUN.mkdir(exist_ok=True)
    lock=(RUN/'.mirror.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUN/'mirror.pid').write_text(str(os.getpid())+'\n')
    while True:
        code='from pathlib import Path;import json;r=Path('+repr(str(SOURCE))+');p=r/"status.json";print(json.dumps({"status":json.loads(p.read_text()) if p.exists() else {"state":"initializing"},"comparison_exists":(r/"comparison.json").exists()}))'
        observation=json.loads(remote([REMOTE/'.venv-eval/bin/python','-c',code]))
        write_json(RUN/'remote_status.json',observation['status'])
        if observation['comparison_exists']:
            receive(SOURCE/'comparison.json',RUN/'comparison.json')
            subprocess.run([str(ROOT/'.venv-eval/bin/python'),str(ROOT/'scripts/build_stage_evaluation_results.py')],cwd=ROOT,check=True)
        if observation['status']['state'] in ['completed','failed']:return
        time.sleep(60)


if __name__=='__main__':main()
