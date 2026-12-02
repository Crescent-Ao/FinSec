"""Mirror the independent A100 run status through the authorized SSH connection."""
import json
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = '/srv/finsec'
REMOTE_SCRIPT = '''
import json,shutil
from pathlib import Path
root=Path('/srv/finsec')
run=Path((root/'reports/latest_a100_run.txt').read_text().strip())
result={'run':str(run),'host':'training-host.invalid','port':2223,'free_disk_GiB':shutil.disk_usage(run).free/1024**3}
for name,key in [('status.json','status'),('actual_runtime.json','runtime'),('runtime_progress.json','progress'),('first_gradient_sync.json','first_gradient_check'),('memory_tuning.json','memory_tuning'),('sft_config.json','training_config')]:
    path=run/name
    if path.exists():
        try: result[key]=json.loads(path.read_text())
        except json.JSONDecodeError: pass
result['checkpoints']=[str(p) for p in (run/'training').glob('*/checkpoint-*')]
print(json.dumps(result))
'''


def main():
    command = ['ssh','-S',str(ROOT/'.cache/a100-control.sock'),'-o','BatchMode=yes',
               '-o','ConnectTimeout=12','-p','2223','trainer@training-host.invalid',
               REMOTE_ROOT+'/.venv/bin/python -c '+shlex.quote(REMOTE_SCRIPT)]
    path = ROOT/'reports/a100_training_status.json'
    while True:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
            report = json.loads(result.stdout)
            report['mirrored_utc'] = datetime.now(timezone.utc).isoformat()
            temporary = path.with_suffix('.tmp')
            temporary.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
            temporary.replace(path)
            status = report.get('status',{}).get('phase')
            progress = report.get('progress',{})
            config = report.get('training_config',{})
            micro_batch = config.get('per_device_train_batch_size',12)
            accumulation = config.get('gradient_accumulation_steps',2)
            retained_layers = report.get('memory_tuning',{}).get('selected',{}).get('retained_layers',0)
            lines = ['# A100 续训状态','',f'阶段 {status}','',f"训练目录 {report['run']}",'',
                     f'起点 checkpoint-6000，单卡 batch{micro_batch} × 累计{accumulation}，全局 batch24。',
                     f'BF16 LoRA，保留 {retained_layers} 层激活以减少重计算。',
                     '保留最近两个新检查点，磁盘剩余空间保护线 100GiB。','',
                     '```json',json.dumps(progress,ensure_ascii=False,indent=2),'```','',
                     f"磁盘剩余 {report['free_disk_GiB']:.1f} GiB",'',f"同步时间 {report['mirrored_utc']}"]
            (ROOT/'reports/a100_training_status.md').write_text('\n'.join(lines)+'\n')
            if status in ('completed','failed'):
                break
        except (subprocess.SubprocessError,ValueError,OSError) as error:
            print(datetime.now(timezone.utc).isoformat(),str(error),flush=True)
        time.sleep(30)


if __name__=='__main__':
    main()
