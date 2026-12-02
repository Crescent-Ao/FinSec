"""Plan or explicitly execute the three-objective FinSec trainer without importing GPU packages."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value, root):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def make_plan(config, *, root=ROOT, python=sys.executable):
    root = Path(root).resolve()
    training = config['training']
    integers = ('epochs', 'batch_size', 'micro_batch', 'cb_batch', 'max_length')
    for key in integers:
        if type(training[key]) is not int or training[key] <= 0:
            raise ValueError(f'training.{key} must be a positive integer')
    if training['micro_batch'] > training['batch_size']:
        raise ValueError('micro_batch cannot exceed batch_size')
    if type(training['seed']) is not int:
        raise ValueError('training.seed must be an integer')
    max_steps = training.get('max_steps', 0)
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError('max_steps must be a nonnegative integer')
    for key in ('lr', 'cb_weight', 'retain_weight'):
        value = training[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'training.{key} must be positive and finite')
    layers = training['cb_layers']
    if not layers or any(type(n) is not int or n < 0 for n in layers) or len(set(layers)) != len(layers):
        raise ValueError('cb_layers must be distinct zero-based nonnegative integers')
    paths = {key: resolve_path(config[key], root) for key in ('base', 'parent', 'data_dir', 'output')}
    command = [str(python), str(root / 'scripts/train_finsec_v2_cb.py'), config.get('arm', 'joint'), str(paths['output']),
               '--base', str(paths['base']), '--parent', str(paths['parent']), '--data-dir', str(paths['data_dir'])]
    for key in ('epochs', 'batch_size', 'micro_batch', 'cb_batch', 'lr', 'cb_weight', 'retain_weight', 'max_length', 'seed'):
        command.extend(['--' + key.replace('_', '-'), str(training[key])])
    command.extend(['--cb-layers', ','.join(map(str, layers)), '--max-steps', str(max_steps)])
    return {'algorithm': 'answer_ce + circuit_breakers + normal_retain', 'command': command,
            'paths': {key: str(value) for key, value in paths.items()}, 'training': training,
            'decoder_layer_indices_zero_based': layers, 'physical_layers_one_based': [n + 1 for n in layers],
            'backward_calls_per_full_step': math.ceil(training['batch_size'] / training['micro_batch']) + 2,
            'optimizer_steps_per_full_step': 1, 'reference_and_base_frozen': True,
            'experiment_reference': config.get('experiment_reference', {})}


def run(args):
    config_path = resolve_path(args.config, ROOT)
    config = json.loads(config_path.read_text())
    plan = make_plan(config, python=args.python)
    plan.update(config=str(config_path), execution_requested=args.execute)
    if args.execute:
        paths = {key: Path(value) for key, value in plan['paths'].items()}
        required = [paths['base'] / 'config.json', paths['parent'] / 'adapter_config.json',
                    paths['parent'] / 'adapter_model.safetensors']
        required += [paths['data_dir'] / 'train' / (name + '.jsonl') for name in ('safety', 'finance', 'audit')]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError('Prepare model, parent and training data first: ' + ', '.join(missing))
        output = paths['output']
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f'Use a new, empty training output directory: {output}')
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.execute:
        subprocess.run(plan['command'], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus), check=True)
    return plan
