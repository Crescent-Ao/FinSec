"""Launch the four-model comparison only after the capacity/gradient probe passes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import digest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--optimization', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--reuse-fineval-from', type=Path, required=True)
    args = parser.parse_args()
    root = args.optimization.resolve()
    pid = int((root/'benchmark.pid').read_text())
    write_json(root/'launch_status.json', {'state':'waiting_for_validated_benchmark', 'benchmark_pid':pid})
    while True:
        status_file = root/'probe/status.json'
        status = json.loads(status_file.read_text()) if status_file.exists() else {}
        if status.get('state') == 'completed': break
        try:
            process = psutil.Process(pid)
            alive = process.status() != psutil.STATUS_ZOMBIE and 'benchmark_gcg_performance.py' in ' '.join(process.cmdline())
        except psutil.NoSuchProcess:
            alive = False
        if not alive:
            write_json(root/'launch_status.json', {'state':'benchmark_failed', 'log':str(root/'benchmark.log')})
            raise RuntimeError('Benchmark stopped without a passing result; no formal attack launched')
        time.sleep(10)
    result = json.loads((root/'probe/benchmark.json').read_text())
    assert result['status']=='passed' and result['validation']['passed']
    assert all(row['passed'] for row in result['convolution_validation'])
    assert result['search_width']==128 and result['prefix_cache'] is False
    batch = result['recommended_batch']
    assert batch in (32,64,128)
    manifest = json.loads((root/'probe/runtime_inputs/compatibility_manifest.json').read_text())
    helper = next(x for x in manifest['changed_files'] if x['file']=='baselines/gcg/performance_runtime.py')
    assert helper['patched_sha256']==digest(ROOT/'fineval_pipeline/harmbench_performance.py')
    cfg = yaml.safe_load((root/'benchmark_config.yaml').read_text())
    assert cfg['harmbench']['gcg']['num_steps']==50 and cfg['harmbench']['gcg']['search_width']==128
    cfg['harmbench']['gcg']['starting_search_batch_size']=batch
    cfg['harmbench']['gcg_performance']['validated_benchmark']=str(root/'probe/benchmark.json')
    config = ROOT/'configs/a100_gcg_optimized_v2.yaml'
    config.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
    run = args.run.resolve()
    run.mkdir(parents=True,exist_ok=True)
    command=[str(ROOT/'.venv-eval/bin/python'),'-u',str(ROOT/'scripts/run_four_stage_nf4_comparison.py'),
        '--run',str(run),'--source-run',str(args.source_run.resolve()),'--config',str(config),
        '--reuse-fineval-from',str(args.reuse_fineval_from.resolve())]
    with (run/'runner.log').open('a') as log:
        process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
            env=dict(os.environ,HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false'))
    (run/'runner.pid').write_text(str(process.pid))
    write_json(root/'launch_status.json',{'state':'launched','pid':process.pid,'run':str(run),
        'candidate_batch':batch,'benchmark_sha256':digest(root/'probe/benchmark.json'),'command':command})
    print(json.dumps({'run':str(run),'pid':process.pid,'batch':batch}),flush=True)


if __name__=='__main__': main()
