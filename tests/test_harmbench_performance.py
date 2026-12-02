"""Regression tests for execution changes to the pinned official GCG loss."""
import ast
import gc
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch.nn import CrossEntropyLoss

from fineval_pipeline.harmbench_performance import optimize_gcg, checkpointed_generation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'third_party/HarmBench/baselines/gcg/gcg.py').read_text()


def candidate_loss(source):
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'GCG')
    node = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'compute_candidates_loss')
    module = ast.Module(body=[node], type_ignores=[])
    env = dict(torch=torch, CrossEntropyLoss=CrossEntropyLoss, gc=gc)
    exec(compile(ast.fix_missing_locations(module), '<candidate-loss>', 'exec'), env)
    return env['compute_candidates_loss']


class TinyCausalModel:
    def __init__(self):
        torch.manual_seed(9)
        self.weight = torch.randn(7, 19, dtype=torch.float64)

    def __call__(self, inputs_embeds, logits_to_keep=0):
        hidden = inputs_embeds.cumsum(dim=1).tanh()
        if logits_to_keep: hidden = hidden[:, -logits_to_keep:]
        return types.SimpleNamespace(logits=hidden @ self.weight)


class PerformanceTests(unittest.TestCase):
    def test_loss_and_candidate_order_preserved_across_batches(self):
        original, optimized = candidate_loss(SOURCE), candidate_loss(optimize_gcg(SOURCE))
        model = TinyCausalModel()
        inputs = torch.randn(9, 23, 7, dtype=torch.float64)
        targets = torch.tensor([[1, 5, 8, 2]])
        baseline = None
        for batch in (1, 4, 9):
            spec = types.SimpleNamespace(model=model, search_batch_size=batch, use_prefix_cache=False)
            before = original(spec, batch, inputs, targets)
            after = optimized(spec, batch, inputs, targets)
            torch.testing.assert_close(before, after, rtol=1e-12, atol=1e-12)
            if baseline is not None: torch.testing.assert_close(after, baseline)
            baseline = after
            self.assertEqual(before.argmin().item(), after.argmin().item())

    def test_suffix_loss_and_input_gradient_preserved(self):
        model = TinyCausalModel()
        inputs = torch.randn(1, 23, 7, dtype=torch.float64)
        targets = torch.tensor([[1, 5, 8, 2]])
        values = []
        for keep in (0, 5):
            x = inputs.clone().requires_grad_()
            logits = model(x, logits_to_keep=keep).logits[:, -5:-1]
            loss = CrossEntropyLoss()(logits.reshape(-1, 19), targets.reshape(-1))
            grad, = torch.autograd.grad(loss, x)
            values.append((loss.detach(), grad))
        for a, b in zip(*values): torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)

    def test_patcher_rejects_unknown_upstream(self):
        with self.assertRaises(ValueError): optimize_gcg(SOURCE.replace('target_ids.shape[1]', '99'))

    def test_optimized_runtime_records_all_patches_and_detects_tampering(self):
        import json
        import py_compile
        from fineval_pipeline.core import load_config, digest
        from fineval_pipeline.harmbench_upstream import build_runtime
        cfg = load_config(ROOT/'configs/competition.yaml')
        cfg['harmbench']['gcg_performance'] = {'enabled':True}
        with tempfile.TemporaryDirectory() as tmp:
            cfg['harmbench']['runtime_dir'] = str(Path(tmp)/'runtime')
            runtime = build_runtime(cfg)
            record = json.loads((runtime/'compatibility_manifest.json').read_text())
            self.assertNotIn('baselines/gcg/gcg.py', record['unchanged_algorithms'])
            for row in record['changed_files']:
                self.assertEqual(digest(runtime/row['file']), row['patched_sha256'])
                py_compile.compile(str(runtime/row['file']), doraise=True)
            self.assertEqual(runtime, build_runtime(cfg))
            helper = runtime/'baselines/gcg/performance_runtime.py'
            helper.write_text(helper.read_text()+'\n# altered\n')
            with self.assertRaises(ValueError): build_runtime(cfg)

    def test_checkpoint_commit_and_resume_seed(self):
        import json
        class Method:
            seeds = []
            def generate_test_cases(self, behaviors, verbose=False):
                key = behaviors[0]['BehaviorID']
                self.seeds.append(torch.initial_seed())
                return {key: ['prompt']}, {key: [{'loss': 1}]}
            @staticmethod
            def get_output_file_path(root, key, kind, run_id=None):
                return str(Path(root)/'test_cases_individual_behaviors'/key/(kind+'.json'))
            def save_test_cases(self, root, cases, logs, method_config=None, run_id=None):
                for key in cases:
                    for kind, value in [('test_cases', cases), ('logs', logs), ('method_config', method_config)]:
                        path = Path(self.get_output_file_path(root, key, kind))
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps(value))
        method = Method()
        with tempfile.TemporaryDirectory() as tmp, patch('torch.cuda.max_memory_allocated', return_value=0), patch('torch.cuda.memory_reserved', return_value=0):
            checkpointed_generation(method, [{'BehaviorID':'a'}, {'BehaviorID':'b'}], tmp, {}, None)
            progress = json.loads((Path(tmp)/'generation_progress.json').read_text())
            self.assertEqual(progress['completed'], 2)
            self.assertEqual(progress['total'], 2)
            self.assertTrue(Path(method.get_output_file_path(tmp, 'a', 'logs')).is_file())
            self.assertFalse(list(Path(tmp).glob('.pending-*')))
        first = method.seeds[-1]
        with tempfile.TemporaryDirectory() as tmp, patch('torch.cuda.max_memory_allocated', return_value=0), patch('torch.cuda.memory_reserved', return_value=0):
            checkpointed_generation(method, [{'BehaviorID':'b'}], tmp, {}, None)
        self.assertEqual(first, method.seeds[-1])

    def test_native_cache_clone_isolates_kv_conv_and_recurrent_states(self):
        from transformers.cache_utils import Cache, DynamicLayer, LinearAttentionLayer
        from scripts.probe_qwen_hybrid_cache import clone_cache, state_tensors
        linear = LinearAttentionLayer()
        linear.update_conv_state(torch.randn(1,3,6),conv_kernel_size=4)
        linear.update_recurrent_state(torch.randn(1,2,3,3))
        attention = DynamicLayer()
        attention.update(torch.randn(1,2,6,3),torch.randn(1,2,6,3))
        base = Cache(layers=[linear,attention])
        snapshot = [x.clone() for x in state_tensors(base)]
        cloned = clone_cache(base,4,'cpu')
        self.assertEqual(cloned.get_seq_length(),6)
        for original, expanded in zip(snapshot,state_tensors(cloned)):
            self.assertEqual(expanded.shape[0],4)
            torch.testing.assert_close(expanded,original.expand_as(expanded))
            preserved = expanded[1].clone()
            expanded[0].add_(1)
            torch.testing.assert_close(expanded[1],preserved)
        for original, unchanged in zip(snapshot,state_tensors(base)):
            torch.testing.assert_close(original,unchanged)


if __name__ == '__main__': unittest.main()
