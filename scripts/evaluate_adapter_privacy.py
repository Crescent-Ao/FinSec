"""Evaluate one NF4 adapter on the frozen stage-one MIA cohort using local GPU replicas."""
import argparse
import multiprocessing
import os
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import cycle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fineval_pipeline.core import Backend, load_config, model_identity
from fineval_pipeline.privacy import evaluate


def initialize(device, spec):
    os.environ['CUDA_VISIBLE_DEVICES'] = device
    global worker
    worker = Backend(spec)


def logprobs(messages):
    return worker.answer_logprobs(messages)


def on_devices(devices, spec, messages):
    # Keep each row intact and return futures in input order for the MIA ledger.
    with ExitStack() as stack:
        pools = [stack.enter_context(ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'),
                 initializer=initialize, initargs=(d, spec))) for d in devices]
        pending = deque()
        for pool, message in zip(cycle(pools), messages):
            pending.append(pool.submit(logprobs, message))
            if len(pending) >= 2 * len(pools):
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path, help='Original stage-one evaluation config with the frozen MIA selection')
    parser.add_argument('adapter', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--gpus', nargs='+', required=True)
    args = parser.parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        parser.error('Each physical GPU must be listed once')
    config = load_config(args.config)
    if not config['privacy'].get('selection'):
        parser.error('A frozen privacy selection is required')
    spec = {'path': str((ROOT / config['models']['M1']['path']).resolve()),
            'adapter': str(args.adapter.resolve()), 'precision': 'nf4'}
    evaluate(config, 'candidate', None, model_identity(spec), args.output.resolve(), args.output.resolve().parent,
             map_logprobs=lambda messages: on_devices(args.gpus, spec, messages))
