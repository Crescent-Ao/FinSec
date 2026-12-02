"""Mirror existing Swift JSONL metrics into TensorBoard without touching training."""
import argparse
import json
import math
import os
import time
from collections import deque
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def records_from(path, offset=0):
    records = []
    with path.open('rb') as stream:
        stream.seek(offset)
        while True:
            line = stream.readline()
            if not line or not line.endswith(b'\n'):
                break
            offset = stream.tell()
            try:
                row = json.loads(line)
                step = int(row['global_step/max_steps'].split('/')[0])
                total = int(row['global_step/max_steps'].split('/')[1])
            except (ValueError, KeyError, TypeError):
                continue
            records.append((step, total, row))
    return records, offset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    run = args.run.resolve()
    directory = run/'tensorboard'
    directory.mkdir(exist_ok=True)
    import fcntl
    lock = (directory/'bridge.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    writer = None
    previous_paths = []
    active_path = None
    offset = 0
    recent_loss = deque(maxlen=100)
    last_step = 0
    anchor_time = time.time()

    def emit(step, total, row):
        nonlocal last_step
        tags = {'loss': 'loss/train', 'eval_loss': 'loss/validation',
                'grad_norm': 'optimizer/grad_norm', 'learning_rate': 'optimizer/learning_rate',
                'memory(GiB)': 'resources/peak_vram_gib'}
        for name, tag in tags.items():
            if name not in row:
                continue
            value = float(row[name])
            if not math.isfinite(value):
                continue
            writer.add_scalar(tag, value, step)
            if name == 'loss':
                recent_loss.append(value)
                writer.add_scalar('loss/train_sma100', sum(recent_loss)/len(recent_loss), step)
        writer.add_scalar('progress/percent', 100*step/total, step)
        last_step = step

    try:
        while True:
            paths = sorted((run/'training').glob('*/logging.jsonl'))
            if not paths:
                time.sleep(args.interval)
                continue
            rebuild = paths != previous_paths or (active_path and active_path.stat().st_size < offset)
            if rebuild:
                if writer:
                    writer.close()
                writer = SummaryWriter(str(directory/'M1'), purge_step=0, flush_secs=5)
                recent_loss.clear()
                merged = {}
                for path in paths:
                    rows, end = records_from(path)
                    # A new Swift attempt can replay updates after its checkpoint.
                    # Discard superseded metrics from the abandoned attempt.
                    if rows:
                        first_step = rows[0][0]
                        merged = {step: item for step, item in merged.items() if step < first_step}
                    for step, total, row in rows:
                        previous = merged.get(step, (total, {}))[1]
                        merged[step] = (total, previous | row)
                    if path == paths[-1]:
                        offset = end
                for step, (total, row) in sorted(merged.items()):
                    emit(step, total, row)
                active_path = paths[-1]
                previous_paths = paths
            else:
                rows, offset = records_from(active_path, offset)
                for step, total, row in rows:
                    emit(step, total, row)
            writer.flush()
            state = {'pid': os.getpid(), 'run': str(run), 'source': str(active_path),
                     'last_step': last_step, 'updated_unix': time.time(), 'started_unix': anchor_time,
                     'sync_interval_seconds': args.interval, 'tensorboard_logdir': str(directory),
                     'cpu_affinity': sorted(os.sched_getaffinity(0)), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
            temporary = directory/'bridge_status.tmp'
            temporary.write_text(json.dumps(state, indent=2)+'\n')
            temporary.replace(directory/'bridge_status.json')
            time.sleep(args.interval)
    finally:
        if writer:
            writer.close()


if __name__ == '__main__':
    main()
