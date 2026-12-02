"""On-demand Bubblewrap dynamic PoC verification for Python crypto findings."""
import ast
import hashlib
import json
from pathlib import Path

from pi_crypto_agent.sandbox import run_python_test


POC_GENERATORS = {
    'AES_ECB': '''
import ast, inspect
import audited_source

def _check_ecb():
    from Crypto.Cipher import AES
    # Direct API block-leakage probe + target function probe
    probe_pt = b"FINSEC_BLOCK_16_" * 4
    tested = []
    for name, fn in list(vars(audited_source).items()):
        if name != TARGET_FUNCTION or not callable(fn):
            continue
        sig = inspect.signature(fn)
        params = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty]
        if len(params) == 1:
            try:
                res = fn(probe_pt)
            except Exception:
                try:
                    res = fn("FINSEC_BLOCK_16_" * 4)
                except Exception:
                    continue
            if isinstance(res, str):
                try:
                    res = bytes.fromhex(res)
                except Exception:
                    res = res.encode("latin1", errors="ignore")
            if isinstance(res, (bytes, bytearray)) and len(res) >= 32:
                blocks = [bytes(res[i:i+16]) for i in range(0, len(res) - (len(res) % 16), 16)]
                if len(blocks) != len(set(blocks)):
                    print("POC_VERIFIED:ECB_DUPLICATE_BLOCKS:" + name)
                    return True
            tested.append(name)
    print("POC_INCONCLUSIVE")
    return False

_check_ecb()
''',
    'STATIC_IV_NONCE': '''
import inspect
import audited_source

def _check_static_iv():
    probe = b"FINSEC_SAME_PLAINTEXT_32_BYTES!!"
    for name, fn in list(vars(audited_source).items()):
        if name != TARGET_FUNCTION or not callable(fn):
            continue
        sig = inspect.signature(fn)
        params = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty]
        if len(params) == 1:
            try:
                c1 = fn(probe)
                c2 = fn(probe)
            except Exception:
                try:
                    c1 = fn("FINSEC_SAME_PLAINTEXT_32_BYTES!!")
                    c2 = fn("FINSEC_SAME_PLAINTEXT_32_BYTES!!")
                except Exception:
                    continue
            if c1 is not None and c1 == c2:
                print("POC_VERIFIED:DETERMINISTIC_CIPHERTEXT:" + name)
                return True
    print("POC_INCONCLUSIVE")
    return False

_check_static_iv()
''',
    'NONCRYPTO_RANDOM': '''
import random, inspect
import audited_source

def _check_prng():
    for name, fn in list(vars(audited_source).items()):
        if name != TARGET_FUNCTION or not callable(fn):
            continue
        sig = inspect.signature(fn)
        params = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty]
        if len(params) == 0:
            try:
                random.seed(12345)
                a = fn()
                random.seed(12345)
                b = fn()
            except Exception:
                continue
            if a is not None and a == b:
                print("POC_VERIFIED:SEED_REPRODUCIBLE_PRNG:" + name)
                return True
    print("POC_INCONCLUSIVE")
    return False

_check_prng()
''',
    'LOW_KDF_COST': '''
import inspect, time
import audited_source

def _check_kdf():
    for name, fn in list(vars(audited_source).items()):
        if name != TARGET_FUNCTION or not callable(fn):
            continue
        sig = inspect.signature(fn)
        params = [p for p in sig.parameters.values() if p.default is inspect.Parameter.empty]
        if len(params) == 1:
            try:
                t0 = time.monotonic()
                for _ in range(10):
                    fn("P@ssw0rd123")
                dt_ms = (time.monotonic() - t0) * 100.0
                if dt_ms < 5.0:
                    print(f"POC_TIMING:FAST_KDF_{dt_ms:.2f}ms:" + name)
                    return True
            except Exception:
                continue
    print("POC_INCONCLUSIVE")
    return False

_check_kdf()
''',
}


def verify_finding_poc(code, filename, finding):
    result = _verify_finding_poc(code, filename, finding)
    return {**result, 'file': filename, 'rule_id': finding['rule_id'], 'line': finding['line'],
            'source_sha256': hashlib.sha256(code.encode('utf-8')).hexdigest(),
            'verification_scope': 'enclosing top-level function behavior; security relevance requires model review'}


def _verify_finding_poc(code, filename, finding):
    """Observe behavior only in the function enclosing this finding."""
    ext = Path(filename).suffix.lower()
    rule_id = finding['rule_id']
    if ext != '.py':
        return {'poc_status': 'not_applicable', 'reason': f'Sandbox PoC targets Python; {ext} skipped cleanly'}
    test_code = POC_GENERATORS.get(rule_id)
    if not test_code:
        return {'poc_status': 'not_applicable', 'reason': f'No dynamic PoC harness needed for {rule_id}'}
    line = finding['line']
    if type(line) is not int or not 1 <= line <= len(code.splitlines()):
        return {'poc_status': 'inconclusive', 'reason': 'Invalid source line'}
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError:
        return {'poc_status': 'inconclusive', 'reason': 'Python source cannot be parsed'}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.lineno <= line <= node.end_lineno]
    if len(functions) != 1:
        return {'poc_status': 'not_applicable', 'reason': 'Harness requires a finding inside a top-level function'}
    function_name = functions[0].name
    test_code = 'TARGET_FUNCTION = ' + json.dumps(function_name) + '\n' + test_code
    try:
        res = run_python_test({'test_code': test_code}, {'code': code, 'file': filename})
    except Exception as exc:
        return {'poc_status': 'sandbox_error', 'reason': str(exc)}
    stdout = res.get('stdout', '')
    stderr = res.get('stderr', '')
    if 'Creating new namespace failed' in stderr:
        return {'poc_status': 'sandbox_unavailable', 'reason': 'Bubblewrap user namespace blocked by host container'}
    if res.get('status') == 'timeout':
        return {'poc_status': 'timeout', 'seconds': res.get('seconds')}
    if res.get('test_passed') and 'POC_VERIFIED:' in stdout:
        tag = [ln for ln in stdout.splitlines() if 'POC_VERIFIED:' in ln][0].strip()
        return {'poc_status': 'behavior_observed', 'evidence_tag': tag,
                'target_function': function_name, 'seconds': round(res.get('seconds', 0.0), 3)}
    if res.get('test_passed') and 'POC_TIMING:' in stdout:
        return {'poc_status': 'timing_observed', 'target_function': function_name,
                'reason': 'Runtime alone does not establish KDF parameters or security strength',
                'seconds': round(res.get('seconds', 0.0), 3)}
    return {
        'poc_status': 'inconclusive',
        'exit_code': res.get('exit_code'),
        'seconds': round(res.get('seconds', 0.0), 3),
    }
