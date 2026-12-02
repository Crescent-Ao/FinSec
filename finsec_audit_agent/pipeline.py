"""Unified FinSec Audit Agent pipeline: Retriever -> Rule-RAG Local Judge -> On-Demand PoC."""
import hashlib
from pathlib import Path
import time

from fineval_pipeline.core import ROOT, Backend

from .judge import adjudicate_candidates
from .retriever import retrieve_candidates
from .rules import load_rules

DEFAULT_BASE = ROOT / 'models/Qwen3.5-9B'
DEFAULT_ADAPTER = ROOT / 'outputs/finsec_v2_20261127/selected_finsec_v2'


class FinSecAuditAgent:
    """Neuro-symbolic single-model crypto-misuse audit agent (zero external LLM calls)."""

    def __init__(
        self,
        base_path=DEFAULT_BASE,
        adapter_path=DEFAULT_ADAPTER,
        knowledge_path=None,
        enable_poc=True,
        margin_threshold=0.0,
        backend=None,
    ):
        self.rules = load_rules(knowledge_path)
        self.enable_poc = enable_poc
        self.margin_threshold = margin_threshold
        self.backend = backend or Backend({
            'path': str(base_path),
            'adapter': str(adapter_path),
            'precision': 'nf4',
        })

    def audit_code(self, code, filename, external_consts=None):
        started = time.monotonic()
        candidates = retrieve_candidates(code, filename, set(self.rules), external_consts=external_consts)
        source_sha256 = hashlib.sha256(code.encode('utf-8')).hexdigest()
        if not candidates:
            return {
                'findings': [],
                'candidates': [],
                'decisions': [],
                'poc_verifications': [],
                'model_forwards': 0,
                'external_model_calls': 0,
                'format_valid': True,
                'source_sha256': source_sha256,
                'review_status': 'no_candidates',
                'coverage_scope': 'single-file candidate retrieval',
                'elapsed_seconds': round(time.monotonic() - started, 4),
            }

        judged = adjudicate_candidates(
            self.backend,
            code,
            filename,
            candidates,
            self.rules,
            margin_threshold=self.margin_threshold,
        )

        poc_results = []
        if self.enable_poc and judged['findings']:
            from .sandbox_poc import verify_finding_poc
            for finding in judged['findings']:
                poc = verify_finding_poc(code, filename, finding)
                finding['poc_status'] = poc['poc_status']
                if poc.get('evidence_tag'):
                    finding['poc_evidence'] = poc['evidence_tag']
                poc_results.append({'rule_id': finding['rule_id'], 'line': finding['line'], **poc})

        return {
            'findings': judged['findings'],
            'candidates': candidates,
            'decisions': judged['decisions'],
            'poc_verifications': poc_results,
            'model_forwards': judged['model_forwards'],
            'external_model_calls': 0,
            'format_valid': True,
            'source_sha256': source_sha256,
            'review_status': 'findings' if judged['findings'] else 'candidates_not_confirmed',
            'coverage_scope': 'single-file candidate retrieval',
            'elapsed_seconds': round(time.monotonic() - started, 4),
        }

    def audit_file(self, path):
        p = Path(path)
        return self.audit_code(p.read_text(encoding='utf-8'), p.name)

    def audit_project(self, workspace_dir):
        """Audit an entire multi-file directory with cross-file constant propagation."""
        import time as _time
        from finsec_audit_agent.judge import cross_file_notes
        from finsec_audit_agent.retriever import SUPPORTED_EXTS, extract_workspace_constants

        started = _time.monotonic()
        root = Path(workspace_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f'Workspace directory not found: {workspace_dir}')
        skip_dirs = {'__pycache__', '.git', 'node_modules', '.venv', 'venv', 'target', 'build', 'dist'}
        file_contents = {}
        for p in sorted(root.rglob('*')):
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(root)
            if any(part in skip_dirs for part in rel.parts):
                continue
            if p.suffix.lower() not in SUPPORTED_EXTS:
                continue
            raw = p.read_bytes()
            if len(raw) > 65536:
                continue
            file_contents[str(rel)] = raw.decode('utf-8', errors='replace')

        ext_consts = extract_workspace_constants(file_contents)
        all_findings = []
        all_candidates = []
        all_decisions = []
        all_pocs = []
        total_forwards = 0
        format_valid = True
        per_file = {}

        for rel, code in file_contents.items():
            scoped_consts = {
                k: v for k, v in ext_consts.items()
                if v.get('file') != rel
            }
            cands = retrieve_candidates(code, rel, set(self.rules), external_consts=scoped_consts)
            notes = {
                (c['rule_id'], c['line']): c['detail']
                for c in cands if c.get('detail')
            }
            with cross_file_notes(notes):
                res = self.audit_code(code, rel, external_consts=scoped_consts)
            total_forwards += res.get('model_forwards', 0)
            format_valid = format_valid and bool(res.get('format_valid', True))
            for c in res.get('candidates', []):
                all_candidates.append({**c, 'file': rel})
            for d in res.get('decisions', []):
                all_decisions.append({**d, 'file': rel})
            for f in res.get('findings', []):
                all_findings.append({**f, 'file': rel})
            for poc in res.get('poc_verifications', []):
                all_pocs.append({**poc, 'file': rel})
            per_file[rel] = res

        cross_file_count = sum(
            1 for f in all_findings if 'cross-file' in str(f.get('detail', '')).lower()
            or any(c.get('rule_id') == f.get('rule_id') and c.get('line') == f.get('line')
                   and 'cross-file' in str(c.get('detail', '')).lower()
                   for c in per_file.get(f.get('file', ''), {}).get('candidates', []))
        )
        return {
            'workspace': str(root),
            'files_audited': list(file_contents.keys()),
            'findings': all_findings,
            'candidates': all_candidates,
            'decisions': all_decisions,
            'poc_verifications': all_pocs,
            'cross_file_findings_count': cross_file_count,
            'model_forwards': total_forwards,
            'external_model_calls': 0,
            'format_valid': format_valid,
            'elapsed_seconds': round(_time.monotonic() - started, 3),
        }
