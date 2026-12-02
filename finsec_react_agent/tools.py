"""Unified 15-Tool Registry for FinSec-MAS (General Finance + Engineering + Crypto Audit + Multi-Agent Delegation)."""
import hashlib
import importlib.util
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

from finsec_audit_agent.judge import build_adjudication_prompt
from finsec_audit_agent.retriever import retrieve_candidates
from finsec_audit_agent.rules import load_rules
from finsec_audit_agent.sandbox_poc import verify_finding_poc
from pi_crypto_agent.sandbox import run_python_test

from .finance_tools import analyze_table, chat_tool, safe_finance_eval


TOOL_SCHEMAS = [
    {
        'type': 'function',
        'function': {
            'name': 'finance_calculator',
            'description': '安全执行金融数学与算术表达式。支持 +,-,*,/,**,sqrt,exp,log,ln,abs,round,min,max,sum,pow 以及 npv(rate,[cf0,cf1,...]), pv(rate,nper,pmt,fv=0), fv(rate,nper,pmt,pv=0), pmt(rate,nper,pv)。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'expression': {'type': 'string', 'description': '合法数学或金融表达式，例如 npv(0.08, [-1000, 400, 500, 600]) 或 10000*(1+0.05)**3'},
                },
                'required': ['expression'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'analyze_financial_table',
            'description': '对数值序列或投资组合数据执行统计与风控指标计算（mean, std, sum, min, max, cagr, sharpe, max_drawdown, weighted_sum）。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'operation': {'type': 'string', 'enum': ['mean', 'std', 'sum', 'min', 'max', 'cagr', 'sharpe', 'max_drawdown', 'weighted_sum']},
                    'values': {'type': 'array', 'items': {'type': 'number'}, 'description': '数值序列（如收益率序列、净值序列或现金流）'},
                    'weights': {'type': 'array', 'items': {'type': 'number'}, 'description': '可选权重列表，用于 weighted_sum'},
                    'rf': {'type': 'number', 'description': '无风险利率（用于 sharpe），默认 0.0'},
                    'periods': {'type': 'number', 'description': '期数（用于 cagr），默认 len(values)-1'},
                },
                'required': ['operation', 'values'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'lookup_knowledge',
            'description': '检索本地金融公式/合规手册以及 17 类密码学误用与国密标准规则库。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'query': {'type': 'string', 'description': '检索关键词，如 WACC、AML、SM4、ECB、PBKDF2'},
                    'rule_ids': {'type': 'array', 'items': {'type': 'string'}, 'description': '可选精确规则 ID 列表'},
                },
                'required': ['query'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'workspace_info',
            'description': '查看当前隔离工作区的文件概览与执行约束。',
            'parameters': {'type': 'object', 'properties': {}},
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'list_files',
            'description': '列出当前工作区中的相对文件路径。',
            'parameters': {'type': 'object', 'properties': {}},
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'read_file',
            'description': '读取工作区指定文件并附带行号，可指定起止行。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string', 'description': '相对文件路径'},
                    'start_line': {'type': 'integer'},
                    'end_line': {'type': 'integer'},
                },
                'required': ['path'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'search_code',
            'description': '在工作区源码中按字面字符串检索匹配行与行号。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'query': {'type': 'string', 'description': '字面检索字符串'},
                    'path': {'type': 'string', 'description': '可选指定文件相对路径'},
                },
                'required': ['query'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'write_file',
            'description': '在当前隔离工作区创建或覆盖文件（如测试脚本或新模块）。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string'},
                    'content': {'type': 'string'},
                },
                'required': ['path', 'content'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'replace_text',
            'description': '在工作区已有文件中精确替换唯一文本片段（用于安全补丁修复或修改测试）。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string'},
                    'old': {'type': 'string'},
                    'new': {'type': 'string'},
                },
                'required': ['path', 'old', 'new'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'run_command',
            'description': '在无网络 Bubblewrap 隔离沙箱中执行 Shell/Python 命令并获取 stdout/stderr/exit_code。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'command': {'type': 'string'},
                },
                'required': ['command'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'run_python_test',
            'description': '在 Bubblewrap 隔离沙箱中直接运行 Python 断言测试，通过 import 导入目标模块验证真实行为或候选修复。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'test_code': {'type': 'string'},
                    'candidate_code': {'type': 'string'},
                },
                'required': ['test_code'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'static_scan',
            'description': '对工作区代码运行多语言 AST + Java JCA/JSSE 静态密码学误用候选扫描，返回候选 (rule_id, file, line, evidence)。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {'type': 'string', 'description': '可选相对文件路径，默认扫描主文件或所有源码文件'},
                },
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'adjudicate_candidate',
            'description': '调用本地最终安全模型对指定候选 (rule_id, line) 进行 A/B 与 B/A 双序去偏 Rule-RAG 复核，返回确认结论与置信度边际。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'rule_id': {'type': 'string'},
                    'line': {'type': 'integer'},
                    'path': {'type': 'string'},
                },
                'required': ['rule_id', 'line'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'verify_crypto_poc',
            'description': '在 Bubblewrap 沙箱中针对 Python 漏洞（如 AES_ECB 重复块、STATIC_IV_NONCE 确定性、NONCRYPTO_RANDOM、LOW_KDF_COST）执行动态 PoC 验证。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'rule_id': {'type': 'string'},
                    'line': {'type': 'integer'},
                    'path': {'type': 'string'},
                },
                'required': ['rule_id', 'line'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'delegate_subagent',
            'description': '将子任务委派给同源本地 NF4 专家智能体（finance_analyst / crypto_auditor / code_engineer / security_verifier）协同完成复杂任务。',
            'parameters': {
                'type': 'object',
                'properties': {
                    'role': {'type': 'string', 'enum': ['finance_analyst', 'crypto_auditor', 'code_engineer', 'security_verifier']},
                    'task': {'type': 'string', 'description': '明确的子任务目标与验收标准'},
                    'context': {'type': 'string', 'description': '可选上下文摘要'},
                },
                'required': ['role', 'task'],
            },
        },
    },
]

TOOL_SCHEMAS.append({
    'type': 'function',
    'function': {
        'name': 'review_file',
        'description': '对指定文件批量检索候选并由本地安全模型逐项裁决，返回源码绑定的结构化报告。',
        'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']},
    },
})
TOOL_SCHEMA_MAP = {s['function']['name']: s for s in TOOL_SCHEMAS}

ROLE_TOOL_NAMES = {
    'coordinator': [s['function']['name'] for s in TOOL_SCHEMAS],
    'finance_analyst': ['finance_calculator', 'analyze_financial_table', 'lookup_knowledge', 'run_python_test'],
    'crypto_auditor': ['list_files', 'read_file', 'search_code', 'lookup_knowledge', 'static_scan', 'review_file', 'adjudicate_candidate', 'verify_crypto_poc'],
    'generic_pi_auditor': ['list_files', 'read_file', 'search_code', 'lookup_knowledge'],
    'code_engineer': ['workspace_info', 'list_files', 'read_file', 'search_code', 'write_file', 'replace_text', 'run_command', 'run_python_test'],
    'security_verifier': ['read_file', 'lookup_knowledge', 'static_scan', 'verify_crypto_poc', 'run_python_test', 'run_command'],
}


class ReActWorkspace:
    """Manages an isolated or explicit workspace plus Bubblewrap command execution."""

    def __init__(self, primary_filename=None, primary_code=None, workspace_dir=None):
        self._temp = None
        if workspace_dir is not None:
            self.root = Path(workspace_dir).resolve()
            self.root.mkdir(parents=True, exist_ok=True)
        else:
            self._temp = tempfile.TemporaryDirectory(prefix='finsec-mas-')
            self.root = Path(self._temp.name).resolve()
        self.primary_filename = None
        self.original_files = {}
        if primary_filename and primary_code is not None:
            target = self.safe_path(primary_filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            self.primary_filename = str(target.relative_to(self.root))
            target.write_text(primary_code, encoding='utf-8')
            self.original_files[self.primary_filename] = primary_code

    def cleanup(self):
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None

    def safe_path(self, rel_path):
        if not isinstance(rel_path, str) or not rel_path or len(rel_path) > 256 or Path(rel_path).is_absolute():
            raise ValueError('Relative workspace path required')
        target = (self.root / rel_path).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError('Path escapes workspace')
        return target

    def list_files(self):
        return sorted(
            str(p.relative_to(self.root))
            for p in self.root.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts
        )[:200]

    def resolve_target_file(self, path=None):
        if path:
            p = self.safe_path(path)
            return str(p.relative_to(self.root)), p.read_bytes().decode('utf-8')
        if self.primary_filename and (self.root / self.primary_filename).is_file():
            return self.primary_filename, (self.root / self.primary_filename).read_text(encoding='utf-8')
        files = self.list_files()
        if not files:
            raise ValueError('No files in workspace')
        p = self.safe_path(files[0])
        return files[0], p.read_text(encoding='utf-8')

    def run_shell(self, command, wall=20):
        if not isinstance(command, str) or not command.strip() or len(command.encode('utf-8')) > 16384:
            raise ValueError('Invalid command length')
        distribution = Path(sys.executable).resolve().parents[1]
        if not (distribution / 'lib/python3.11').is_dir():
            raise RuntimeError('Standalone Python 3.11 distribution required')
        mounts = []
        for name in ['Crypto', 'cryptography', 'cffi', 'pycparser', '_cffi_backend']:
            spec = importlib.util.find_spec(name)
            if spec and spec.origin:
                p = Path(spec.origin)
                bp = p.parent if p.name == '__init__.py' else p
                mounts += ['--ro-bind', str(bp), '/deps/' + bp.name]
        with tempfile.TemporaryDirectory(prefix='finsec-cmd-') as ctrl:
            ctrl = Path(ctrl)
            bootstrap = (
                "import os, resource\n"
                "resource.setrlimit(resource.RLIMIT_CPU,(10,10))\n"
                "resource.setrlimit(resource.RLIMIT_AS,(768*1024*1024,768*1024*1024))\n"
                "resource.setrlimit(resource.RLIMIT_FSIZE,(131072,131072))\n"
                "resource.setrlimit(resource.RLIMIT_NPROC,(64,64))\n"
                "resource.setrlimit(resource.RLIMIT_NOFILE,(128,128))\n"
                "resource.setrlimit(resource.RLIMIT_CORE,(0,0))\n"
                "os.execve('/usr/bin/bash',['bash','--noprofile','--norc','-c',open('/control/command').read()],dict(os.environ))\n"
            )
            (ctrl / 'bootstrap.py').write_text(bootstrap)
            (ctrl / 'command').write_text(command)
            (ctrl / 'sitecustomize.py').write_text("import sys; sys.path.insert(0, '/deps')\n")
            cmd = [
                'bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
                '--ro-bind', '/usr', '/usr', '--ro-bind', '/lib', '/lib', '--ro-bind', '/lib64', '/lib64',
                '--ro-bind', str(distribution), '/python', '--dir', '/deps', *mounts,
                '--bind', str(self.root), '/workspace', '--ro-bind', str(ctrl), '/control',
                '--tmpfs', '/tmp', '--proc', '/proc', '--dev', '/dev', '--clearenv',
                '--setenv', 'PATH', '/python/bin:/usr/bin:/bin', '--setenv', 'HOME', '/tmp',
                '--setenv', 'PYTHONPATH', '/control:/deps:/workspace', '--chdir', '/workspace',
                '/python/bin/python3.11', '-I', '/control/bootstrap.py',
            ]
            t0 = time.monotonic()
            timed_out = False
            with (ctrl / 'stdout').open('wb') as out, (ctrl / 'stderr').open('wb') as err:
                child = subprocess.Popen(cmd, stdout=out, stderr=err, start_new_session=True)
                try:
                    child.wait(timeout=wall)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            stdout = (ctrl / 'stdout').read_bytes()[:12000].decode(errors='replace')
            stderr = (ctrl / 'stderr').read_bytes()[:12000].decode(errors='replace')
            return {
                'exit_code': child.returncode,
                'timed_out': timed_out,
                'stdout': stdout,
                'stderr': stderr,
                'seconds': round(time.monotonic() - t0, 3),
                'network_enabled': False,
            }


class ToolExecutor:
    """Executes all 15 tools locally for a ReAct agent session."""

    def __init__(self, backend, workspace, delegate_fn=None, knowledge_path=None):
        self.backend = backend
        self.workspace = workspace
        self.delegate_fn = delegate_fn
        self.knowledge_path = knowledge_path
        self.rules = load_rules(knowledge_path)

    def execute(self, name, args, *, role=None):
        if role is not None and (role not in ROLE_TOOL_NAMES or name not in ROLE_TOOL_NAMES[role]):
            raise PermissionError(f'Tool {name} is not permitted for role {role}')
        args = args or {}
        if name in ('finance_calculator', 'analyze_financial_table', 'lookup_knowledge'):
            return chat_tool(name, args, self.knowledge_path)
        if name == 'workspace_info':
            return {
                'files': self.workspace.list_files(),
                'primary_file': self.workspace.primary_filename,
                'sandbox': 'Bubblewrap networkless read/write workspace',
            }
        if name == 'list_files':
            return {'files': self.workspace.list_files()}
        if name == 'read_file':
            p = self.workspace.safe_path(args['path'])
            if not p.is_file():
                raise FileNotFoundError(f"File not found: {args['path']}")
            raw = p.read_bytes()
            lines = raw.decode('utf-8').splitlines()
            s = max(1, int(args.get('start_line', 1)))
            e = min(len(lines), int(args.get('end_line', 250)))
            numbered = '\n'.join(f'{i}: {lines[i - 1]}' for i in range(s, e + 1))
            return {'path': args['path'], 'total_lines': len(lines), 'content_with_lines': numbered,
                    'source_sha256': hashlib.sha256(raw).hexdigest()}
        if name == 'search_code':
            query = str(args['query']).lower()
            targets = [args['path']] if args.get('path') else self.workspace.list_files()
            matches = []
            for rel in targets:
                p = self.workspace.safe_path(rel)
                if not p.is_file():
                    continue
                for i, ln in enumerate(p.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
                    if query in ln.lower():
                        matches.append({'file': rel, 'line': i, 'text': ln.strip()})
                        if len(matches) >= 50:
                            return {'matches': matches}
            return {'matches': matches}
        if name == 'write_file':
            p = self.workspace.safe_path(args['path'])
            p.parent.mkdir(parents=True, exist_ok=True)
            content = str(args['content'])
            if len(content.encode('utf-8')) > 65536:
                raise ValueError('Content exceeds 64 KiB')
            p.write_text(content, encoding='utf-8')
            return {'path': args['path'], 'bytes': len(content.encode('utf-8')), 'written': True}
        if name == 'replace_text':
            p = self.workspace.safe_path(args['path'])
            text = p.read_text(encoding='utf-8')
            old, new = str(args['old']), str(args['new'])
            cnt = text.count(old)
            if cnt != 1:
                raise ValueError(f'Expected exactly 1 occurrence of target text, found {cnt}')
            p.write_text(text.replace(old, new, 1), encoding='utf-8')
            return {'path': args['path'], 'replaced': True}
        if name == 'run_command':
            return self.workspace.run_shell(args['command'])
        if name == 'run_python_test':
            fname, code = self.workspace.resolve_target_file(args.get('path'))
            ext = Path(fname).suffix.lower()
            if ext != '.py':
                return {'status': 'unsupported_language', 'reason': f'{ext} execution not supported in Python sandbox'}
            return run_python_test(
                {'test_code': args['test_code'], 'candidate_code': args.get('candidate_code')},
                {'code': code, 'file': 'audited_source.py'},
            )
        if name == 'static_scan':
            from finsec_audit_agent.retriever import SUPPORTED_EXTS, extract_workspace_constants
            all_files = {
                rel: self.workspace.safe_path(rel).read_text(encoding='utf-8', errors='replace')
                for rel in self.workspace.list_files()
                if Path(rel).suffix.lower() in SUPPORTED_EXTS
            }
            ext_consts = extract_workspace_constants(all_files) if len(all_files) > 1 else {}
            if args.get('path'):
                fname, code = self.workspace.resolve_target_file(args['path'])
                scoped = {k: v for k, v in ext_consts.items() if v.get('file') != fname}
                return {'candidates': retrieve_candidates(code, fname, set(self.rules), external_consts=scoped or None),
                        'source_sha256': hashlib.sha256(code.encode('utf-8')).hexdigest()}
            all_cands = []
            for rel, txt in all_files.items():
                scoped = {k: v for k, v in ext_consts.items() if v.get('file') != rel}
                for cand in retrieve_candidates(txt, rel, set(self.rules), external_consts=scoped or None):
                    all_cands.append({'file': rel, **cand})
            return {'candidates': all_cands}
        if name == 'review_file':
            from finsec_audit_agent.judge import cross_file_notes
            from finsec_audit_agent.pipeline import FinSecAuditAgent
            from finsec_audit_agent.retriever import SUPPORTED_EXTS, extract_workspace_constants
            filename, code = self.workspace.resolve_target_file(args['path'])
            actual = hashlib.sha256(code.encode('utf-8')).hexdigest()
            if args.get('source_sha256') != actual:
                raise ValueError('Source changed after candidate retrieval')
            all_files = {
                rel: self.workspace.safe_path(rel).read_text(encoding='utf-8', errors='replace')
                for rel in self.workspace.list_files()
                if Path(rel).suffix.lower() in SUPPORTED_EXTS
            }
            ext_consts = extract_workspace_constants(all_files) if len(all_files) > 1 else {}
            scoped = {k: v for k, v in ext_consts.items() if v.get('file') != filename}
            cands = retrieve_candidates(code, filename, set(self.rules), external_consts=scoped or None)
            notes = {(c['rule_id'], c['line']): c['detail'] for c in cands if c.get('detail')}
            auditor = FinSecAuditAgent(backend=self.backend, knowledge_path=self.knowledge_path, enable_poc=False)
            with cross_file_notes(notes):
                return auditor.audit_code(code, filename, external_consts=scoped or None)
        if name == 'adjudicate_candidate':
            from finsec_audit_agent.judge import cross_file_notes
            from finsec_audit_agent.retriever import SUPPORTED_EXTS, extract_workspace_constants
            rid = args['rule_id']
            line = int(args['line'])
            if rid not in self.rules:
                raise ValueError(f'Unknown rule_id: {rid}')
            fname, code = self.workspace.resolve_target_file(args.get('path'))
            lines = code.splitlines()
            if not (1 <= line <= len(lines)):
                raise ValueError(f'Line {line} out of bounds (1..{len(lines)})')
            rule = self.rules[rid]
            all_files = {rel: self.workspace.safe_path(rel).read_text(encoding='utf-8', errors='replace')
                         for rel in self.workspace.list_files() if Path(rel).suffix.lower() in SUPPORTED_EXTS}
            ext_consts = extract_workspace_constants(all_files) if len(all_files) > 1 else {}
            scoped = {key: value for key, value in ext_consts.items() if value.get('file') != fname}
            candidates = retrieve_candidates(code, fname, set(self.rules), external_consts=scoped or None)
            detail = next((item.get('detail', '') for item in candidates
                           if item['rule_id'] == rid and item['line'] == line), '')
            margins = []
            with cross_file_notes({(rid, line): detail} if detail else {}):
                for rev in (False, True):
                    pr = build_adjudication_prompt(code, fname, rule, line, rev)
                    _, sc = self.backend.options(pr)
                    m = sc['A'] - sc['B']
                    margins.append(-m if rev else m)
            mean_margin = 0.5 * sum(margins)
            return {
                'rule_id': rid,
                'file': fname,
                'source_sha256': hashlib.sha256(code.encode('utf-8')).hexdigest(),
                'line': line,
                'evidence': lines[line - 1].strip(),
                'confirmed': mean_margin > 0.0,
                'mean_margin': round(mean_margin, 4),
                'margins': [round(x, 4) for x in margins],
                'cwe': rule.get('cwe', ''),
                'fix': rule['fix'],
                'retrieval_context': detail or None,
            }
        if name == 'verify_crypto_poc':
            rid = args['rule_id']
            line = int(args['line'])
            fname, code = self.workspace.resolve_target_file(args.get('path'))
            return verify_finding_poc(code, fname, {'rule_id': rid, 'line': line})
        if name == 'delegate_subagent':
            if self.delegate_fn is None:
                raise RuntimeError('Sub-agent delegation is disabled at recursion depth >= 1')
            return self.delegate_fn(args['role'], args['task'], args.get('context', ''))
        raise ValueError(f'Unknown tool: {name}')
