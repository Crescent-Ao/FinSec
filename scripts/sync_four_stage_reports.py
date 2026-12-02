"""Mirror the small A100 evaluation reports locally while the remote run proceeds."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--remote-run', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / '.sync.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ssh = 'ssh -S .cache/a100-control.sock -o BatchMode=yes -o ConnectTimeout=15 -p 2223'
    sources = ['trainer@training-host.invalid:' + args.remote_run.rstrip('/') + '/' + name
               for name in ('comparison.md', 'comparison.json', 'status.json', 'plan.json')]
    while True:
        result = subprocess.run(['rsync', '-az', '--timeout=30', '-e', ssh, *sources, str(args.output) + '/'],
                                timeout=90, check=False)
        budget_output=args.output/'pair_api_budget'
        budget_output.mkdir(exist_ok=True)
        budget_sources=['trainer@training-host.invalid:'+args.remote_run.rstrip('/')+'/pair_api_budget/'+name
                        for name in ('ledger.json','campaign_status.json','coverage.json','result.json','pilot_official_pair.json')]
        subprocess.run(['rsync','-az','--ignore-missing-args','--timeout=30','-e',ssh,*budget_sources,str(budget_output)+'/'],
                       timeout=90,check=False)
        status = args.output / 'status.json'
        if result.returncode == 0 and status.exists():
            state=json.loads(status.read_text()).get('state','')
            if state in ('completed', 'completed_with_failures') or state.startswith('superseded'):
                break
        time.sleep(60)


if __name__ == '__main__':
    main()
