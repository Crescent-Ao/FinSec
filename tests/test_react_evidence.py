import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from finsec_audit_agent.pipeline import FinSecAuditAgent
from finsec_audit_agent.sandbox_poc import verify_finding_poc
from finsec_react_agent.tools import ReActWorkspace, ToolExecutor


class EvidenceTests(unittest.TestCase):
    def test_original_nested_audit_filename_is_preserved_on_initialization(self):
        code = 'import hashlib\nx = hashlib.md5(data)\n'
        workspace = ReActWorkspace(primary_filename='synthetic_project/auth.py', primary_code=code)
        try:
            self.assertEqual(workspace.primary_filename, 'synthetic_project/auth.py')
            self.assertEqual(workspace.list_files(), ['synthetic_project/auth.py'])
            self.assertEqual(workspace.resolve_target_file(), ('synthetic_project/auth.py', code))
            self.assertEqual(workspace.resolve_target_file('synthetic_project/auth.py'),
                             ('synthetic_project/auth.py', code))
        finally:
            workspace.cleanup()

    def test_batch_review_rejects_changed_source_before_model_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'auth.py'
            path.write_text('import hashlib\nx = hashlib.md5(data)\n')
            workspace = ReActWorkspace(workspace_dir=directory)
            class Model:
                def options(self, prompt):
                    raise AssertionError('A stale source must not reach the model')
            executor = ToolExecutor(Model(), workspace)
            with self.assertRaisesRegex(ValueError, 'Source changed'):
                executor.execute('review_file', {'path': 'auth.py', 'source_sha256': 'old'},
                                 role='crypto_auditor')

    def test_backend_role_check_precedes_workspace_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ReActWorkspace(workspace_dir=directory)
            executor = ToolExecutor(None, workspace)
            with self.assertRaises(PermissionError):
                executor.execute('write_file', {'path': 'sample.py', 'content': 'pass'},
                                 role='crypto_auditor')
            self.assertFalse((Path(directory) / 'sample.py').exists())

    def test_nested_files_keep_their_path_and_source_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = ReActWorkspace(workspace_dir=directory)
            target = Path(directory) / 'pkg/auth.py'
            target.parent.mkdir()
            source = b'import hashlib\r\nvalue = hashlib.md5(data)\r\n'
            target.write_bytes(source)
            expected = hashlib.sha256(source).hexdigest()
            class Model:
                def options(self, prompt):
                    return 'A', {'A': 1., 'B': 1.}
            executor = ToolExecutor(Model(), workspace)
            viewed = executor.execute('read_file', {'path': 'pkg/auth.py'}, role='crypto_auditor')
            decision = executor.execute('adjudicate_candidate',
                                        {'path': 'pkg/auth.py', 'line': 2, 'rule_id': 'WEAK_HASH'},
                                        role='crypto_auditor')
            self.assertEqual(viewed['source_sha256'], expected)
            self.assertEqual(decision['source_sha256'], expected)
            self.assertEqual(decision['file'], 'pkg/auth.py')

    def test_fast_function_cannot_be_reported_as_a_verified_kdf_vulnerability(self):
        code = 'def derive(password):\n    return password\n'
        with patch('finsec_audit_agent.sandbox_poc.run_python_test',
                   return_value={'test_passed': True, 'stdout': 'POC_TIMING:FAST_KDF_0.01ms:derive',
                                 'stderr': '', 'seconds': .01}):
            result = verify_finding_poc(code, 'source.py', {'rule_id': 'LOW_KDF_COST', 'line': 2})
        self.assertEqual(result['poc_status'], 'timing_observed')
        self.assertEqual(result['source_sha256'], hashlib.sha256(code.encode()).hexdigest())

    def test_module_text_is_not_dynamic_evidence_for_an_unrelated_function(self):
        code = 'MODE = "MODE_ECB"\ndef unrelated(value):\n    return value\n'
        with patch('finsec_audit_agent.sandbox_poc.run_python_test') as sandbox:
            result = verify_finding_poc(code, 'source.py', {'rule_id': 'AES_ECB', 'line': 1})
        sandbox.assert_not_called()
        self.assertEqual(result['poc_status'], 'not_applicable')

    def test_no_candidates_has_an_explicit_retrieval_status(self):
        class Model:
            def options(self, prompt):
                raise AssertionError('Unexpected model invocation')
        result = FinSecAuditAgent(backend=Model(), enable_poc=False).audit_code('x = 1\n', 'a.py')
        self.assertEqual(result['review_status'], 'no_candidates')
        self.assertEqual(result['coverage_scope'], 'single-file candidate retrieval')
