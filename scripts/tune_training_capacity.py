"""Tune live experiment lanes only after their next complete checkpoint.

Global batch remains 16. Disposable 4K probes include padding and preserve the
original training membership. Each stopped driver is restarted even if a probe
fails; unrelated processes and GPUs are never touched.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT/'.venv-eval/bin/python'


def now(): return datetime.now(timezone.utc).isoformat()


def read(path): return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def identity(pid):
    try:
        text = Path(f'/proc/{pid}/stat').read_text()
        fields = text[text.rfind(')')+2:].split()
        return None if fields[0] in ('Z', 'X') else fields[19]
    except FileNotFoundError: return None


def stop_owned(pid, expected):
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    if expected not in command: raise RuntimeError('Process ownership mismatch: '+command)
    captured = {}
    def collect(current):
        if current in captured: return
        captured[current] = identity(current)
        for file in Path(f'/proc/{current}/task').glob('*/children'):
            try: children = file.read_text().split()
            except FileNotFoundError: continue
            for child in children: collect(int(child))
    collect(pid)
    # Freeze the driver before terminating its workers, so it cannot start a
    # subsequent evaluation stage while its training children exit.
    os.kill(pid, signal.SIGSTOP)
    for current, start in captured.items():
        if start is not None and identity(current) == start:
            try: os.kill(current, signal.SIGTERM)
            except ProcessLookupError: pass
    try: os.kill(pid, signal.SIGCONT)
    except ProcessLookupError: pass
    for _ in range(20):
        if all(start is None or identity(current) != start for current, start in captured.items()): break
        time.sleep(1)
    for current, start in captured.items():
        if start is not None and identity(current) == start:
            try: os.kill(current, signal.SIGKILL)
            except ProcessLookupError: pass
    return list(captured)


def ready_checkpoint(run, target):
    for checkpoint in sorted((run/'training').glob(f'*/checkpoint-{target}'), reverse=True):
        required = ['trainer_state.json', 'adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt', 'args.json']
        world = read(run/'accelerated_runtime.json')['world_size']
        required += ['rng_state.pth'] if world == 1 else [f'rng_state_{i}.pth' for i in range(world)]
        if not all((checkpoint/f).is_file() and (checkpoint/f).stat().st_size for f in required): continue
        # Saving finishes before the following log update. This avoids reading
        # optimizer archives while Trainer is still writing them.
        log = checkpoint.parent/'logging.jsonl'
        try:
            last = json.loads(log.read_text().splitlines()[-1])
            step = int(last['global_step/max_steps'].split('/')[0])
        except (ValueError, KeyError, IndexError): continue
        if step <= target: continue
        if read(checkpoint/'trainer_state.json')['global_step'] != target: continue
        for name in ('optimizer.pt', 'scheduler.pt'):
            with zipfile.ZipFile(checkpoint/name) as archive:
                if archive.testzip() is not None: raise RuntimeError('Corrupt checkpoint: '+str(checkpoint))
        return checkpoint
    return None


def main():
    p = argparse.ArgumentParser(); p.add_argument('campaign', type=Path); p.add_argument('work', type=Path)
    a = p.parse_args(); campaign = a.campaign.resolve(); work = a.work.resolve()
    state_path = work/'capacity_tuning.json'
    if state_path.exists(): raise RuntimeError('Capacity tuning has already been scheduled')
    scheduler = read(work/'scheduler_status.json'); registry = read(campaign/'registry.json')
    runs = {trial['id']: Path(trial['run']) for trial in registry['trials']}
    state = {'created_utc': now(), 'global_batch': 16, 'status': 'waiting_for_checkpoints', 'lanes': {}}
    for name in ('control', 'rank_low'):
        runtime = read(runs[name]/'accelerated_runtime.json')
        logs = sorted((runs[name]/'training').glob('*/logging.jsonl'), key=lambda file: file.stat().st_mtime_ns)
        latest = json.loads(logs[-1].read_text().splitlines()[-1])
        step = int(latest['global_step/max_steps'].split('/')[0])
        state['lanes'][name] = {'status': 'waiting_for_checkpoint', 'target_step': (step//250+1)*250,
                                'before_runtime': runtime, 'probes': []}
    save(state_path, state)
    # The independent experiment drivers keep training while this scheduler is
    # stopped. Prevent it from classifying a planned capacity restart as failure.
    stop_owned(scheduler['scheduler_pid'], 'schedule_accelerated_study.py')
    long_rows = (work/'stress.jsonl').read_text().splitlines()
    short = min((work/'performance.jsonl').read_text().splitlines(), key=len)
    mixed = work/'stress_mixed.jsonl'
    mixed.write_text('\n'.join(short if i % 4 == 0 else row for i, row in enumerate(long_rows))+'\n')

    def probe(name, micro, mixed_lengths=False):
        single = name == 'rank_low'; lane = 'single' if single else 'ddp'
        label = f'stress_{lane}_b{micro}_liger' + ('_mixed' if mixed_lengths else '')
        directory = work/label
        # The rank16 single-card batch4 probe is a conservative bound for rank8.
        if not (directory/'exit_code.txt').exists():
            command = [str(PYTHON), str(ROOT/'scripts/benchmark_training.py'), str(work), '--name', label,
                       '--gpus', '1' if single else '0,2', '--micro', str(micro), '--stress', '--liger',
                       '--rank', '8' if single else '16']
            if mixed_lengths: command += ['--stress-file', str(mixed)]
            completed = subprocess.run(command, cwd=ROOT, timeout=1800)
            code = completed.returncode
        else: code = int((directory/'exit_code.txt').read_text())
        result = {'name': label, 'exit_code': code}
        if code == 0:
            metrics = read(directory/'metrics.json')
            result['peak_reserved_GiB'] = max(row['peak_reserved_GiB'] for row in metrics['ranks'])
            result['safe'] = result['peak_reserved_GiB'] <= 22.0
        else:
            text = (directory/'run.log').read_text(errors='replace')
            if 'out of memory' not in text.lower(): raise RuntimeError('Probe failed for a reason other than capacity: '+label)
            result.update(safe=False, reason='CUDA out of memory')
        state['lanes'][name]['probes'].append(result); save(state_path, state)
        return result['safe']

    selected = {'control': 2, 'rank_low': 4}
    deadline = time.monotonic()+7200
    try:
        while any(lane['status'] != 'resumed' for lane in state['lanes'].values()):
            if time.monotonic() > deadline: raise TimeoutError('No complete checkpoint before capacity-tuning deadline')
            for name, lane in state['lanes'].items():
                if lane['status'] != 'waiting_for_checkpoint': continue
                run = runs[name]; checkpoint = ready_checkpoint(run, lane['target_step'])
                if checkpoint is None: continue
                lane.update(status='probing', checkpoint=str(checkpoint)); save(state_path, state)
                # Archive this accelerated attempt separately from the original
                # pre-acceleration attempt, preserving wall time and GPU cost.
                snapshot = read(run/'status.json'); attempt = snapshot['stages']['training']
                attempt = attempt | {'ended_utc': now(), 'world_size': lane['before_runtime']['world_size'],
                                     'reason': 'capacity tuning at complete checkpoint', 'checkpoint': str(checkpoint)}
                stop_owned(scheduler['jobs'][name]['pid'], str(run))
                archive = run/'archived_training_attempts.json'
                save(archive, (read(archive) if archive.exists() else [])+[attempt])
                try:
                    # Ensure CUDA/NCCL allocations have been released before probes.
                    for _ in range(30):
                        used = subprocess.check_output(['nvidia-smi','-i','1' if name == 'rank_low' else '0,2',
                            '--query-gpu=memory.used','--format=csv,noheader,nounits'], text=True)
                        if max(map(int, used.split())) < 1000: break
                        time.sleep(2)
                    else: raise RuntimeError('Owned GPUs did not become idle')
                    for micro in (4, 8):
                        if not probe(name, micro) or not probe(name, micro, mixed_lengths=True): break
                        selected[name] = micro
                finally:
                    spec_path = run/'acceleration.json'; spec = read(spec_path)
                    spec['micro_batch'] = selected[name]
                    lane_label = 'single' if name == 'rank_low' else 'ddp'
                    spec['stress_validation'] = str(work/f'stress_{lane_label}_b{selected[name]}_liger/metrics.json')
                    save(spec_path, spec)
                    command = scheduler['jobs'][name]['command']
                    with (run/'accelerated_driver.log').open('a') as log:
                        child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                                 start_new_session=True, env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
                    scheduler['jobs'][name] = {'pid': child.pid, 'status': 'running', 'command': command, 'started_utc': now()}
                    registry = read(campaign/'registry.json'); registry['workers'][name] = scheduler['jobs'][name]
                    save(campaign/'registry.json', registry); save(work/'scheduler_status.json', scheduler)
                    lane.update(status='resumed', selected_micro_batch=selected[name], driver_pid=child.pid, resumed_utc=now())
                    save(state_path, state)
            time.sleep(10)
        state['status'] = 'completed'
    except BaseException as error:
        state.update(status='failed', error=str(error)); raise
    finally:
        # Low-LR runs later on the DDP lane with the same capacity-tested config.
        spec_path = runs['lr_low']/'acceleration.json'; spec = read(spec_path)
        spec['micro_batch'] = selected['control']
        spec['stress_validation'] = str(work/f"stress_ddp_b{selected['control']}_liger/metrics.json")
        save(spec_path, spec)
        command = [str(PYTHON), str(ROOT/'scripts/schedule_accelerated_study.py'), str(campaign), str(work),
                   '--ddp-micro', str(selected['control']), '--single-micro', str(selected['rank_low'])]
        with (work/'scheduler.log').open('a') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,start_new_session=True)
        (work/'scheduler.pid').write_text(str(child.pid)+'\n')
        state.update(updated_utc=now(), scheduler_pid=child.pid); save(state_path, state)


if __name__ == '__main__': main()
