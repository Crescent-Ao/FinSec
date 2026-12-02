"""Multilingual AST + lightweight constant-propagation retriever and context slicer."""
import ast
from pathlib import Path
import re

SUPPORTED_EXTS = {'.py', '.java', '.js', '.ts', '.go', '.c', '.cpp', '.cs'}

SENSITIVE_COMPARE_RE = re.compile(
    r'(?:mac|hmac|sig|signature|digest|token|auth|secret|tag|checksum|expected|computed|verify)',
    re.I,
)
SECRET_NAME_RE = re.compile(
    r'(?:password|passwd|pwd|secret|api_key|apikey|auth_token|private_key|master_key|jwt_secret)',
    re.I,
)
KEY_NAME_RE = re.compile(
    r'(?<!public_)(?<!pub)(?<!cache_)(?<!sort_)\b(?:aes|hmac|enc|encrypt|signing|secret|cipher|sym|synthetic|card|master)?_?key\b',
    re.I,
)
IV_NAME_RE = re.compile(
    r'(?:^iv$|_iv$|static_iv|fixed_iv|default_iv|nonce|initialization_vector)',
    re.I,
)


def _strip_comments_line(line):
    return line.lstrip().startswith(('#', '//', '/*', '*', 'import ', 'from ', 'package '))


def _add(found, rule_id, line, filename, lines, source='ast', detail=''):
    if 1 <= line <= len(lines):
        key = (rule_id, line)
        if key not in found:
            found[key] = {
                'rule_id': rule_id,
                'file': filename,
                'line': line,
                'evidence': lines[line - 1].strip(),
                'retriever': source,
                'detail': detail,
            }


def _retrieve_python(code, filename, valid_rules):
    lines = code.splitlines()
    found = {}
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError:
        tree = None

    if tree is not None:
        aliases = {}
        constants = {}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for item in node.names:
                    aliases[item.asname or item.name] = item.name
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                for item in node.names:
                    aliases[item.asname or item.name] = f'{mod}.{item.name}'

        def eval_const(node, depth=0):
            if depth > 4 or node is None:
                return None
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                return constants.get(node.id)
            if isinstance(node, ast.BinOp):
                if isinstance(node.op, ast.Mult):
                    a, b = eval_const(node.left, depth + 1), eval_const(node.right, depth + 1)
                    if isinstance(a, (str, bytes)) and isinstance(b, int) and 0 <= b <= 4096:
                        return a * b
                elif isinstance(node.op, ast.Add):
                    a, b = eval_const(node.left, depth + 1), eval_const(node.right, depth + 1)
                    if type(a) is type(b) and isinstance(a, (str, bytes)):
                        return a + b
            if isinstance(node, ast.Call):
                cname = symbol(node.func)
                if cname in ('bytes', 'bytearray') and node.args:
                    if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int):
                        if 0 < node.args[0].value <= 256:
                            return b'\x00' * node.args[0].value
                    if isinstance(node.args[0], ast.List):
                        vals = [eval_const(e, depth + 1) for e in node.args[0].elts]
                        if vals and all(isinstance(v, int) and 0 <= v <= 255 for v in vals):
                            return bytes(vals)
                if isinstance(node.func, ast.Attribute) and node.func.attr == 'encode':
                    base = eval_const(node.func.value, depth + 1)
                    if isinstance(base, str):
                        return base.encode('utf-8', errors='ignore')
                if isinstance(node.func, ast.Attribute) and node.func.attr == 'fromhex' and node.args:
                    hx = eval_const(node.args[0], depth + 1)
                    if isinstance(hx, str):
                        try:
                            return bytes.fromhex(hx)
                        except ValueError:
                            return None
            return None

        def symbol(node):
            if isinstance(node, ast.Name):
                return aliases.get(node.id, node.id)
            if isinstance(node, ast.Attribute):
                parent = symbol(node.value)
                return f'{parent}.{node.attr}' if parent else node.attr
            return ''

        # Pass 1: collect constants
        flagged_key_vars = set()
        flagged_iv_vars = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                val = eval_const(node.value)
                if val is not None:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            constants[tgt.id] = val
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                val = eval_const(node.value)
                if val is not None:
                    constants[node.target.id] = val

        # Pass 2: analyze assignments, calls, comparisons
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                val = eval_const(node.value)
                if isinstance(val, (str, bytes)) and len(val) >= 4:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            if KEY_NAME_RE.search(tgt.id) and len(val) >= 8:
                                _add(found, 'HARDCODED_KEY', node.lineno, filename, lines)
                                flagged_key_vars.add(tgt.id)
                            elif IV_NAME_RE.search(tgt.id) and len(val) >= 8:
                                _add(found, 'STATIC_IV_NONCE', node.lineno, filename, lines)
                                flagged_iv_vars.add(tgt.id)
                            elif SECRET_NAME_RE.search(tgt.id):
                                _add(found, 'HARDCODED_SECRET', node.lineno, filename, lines)
                                flagged_key_vars.add(tgt.id)
                if (isinstance(node.target if hasattr(node, 'target') else None, ast.Attribute) or
                        any(isinstance(t, ast.Attribute) and t.attr == 'verify_mode' for t in node.targets)):
                    src_line = lines[node.lineno - 1]
                    if 'CERT_NONE' in src_line:
                        _add(found, 'TLS_VERIFY_DISABLED', node.lineno, filename, lines)
                if any(isinstance(t, ast.Attribute) and t.attr == 'check_hostname' for t in node.targets):
                    if eval_const(node.value) is False:
                        _add(found, 'TLS_VERIFY_DISABLED', node.lineno, filename, lines)

            elif isinstance(node, ast.Compare):
                if any(isinstance(op, (ast.Eq, ast.NotEq)) for op in node.ops):
                    segment = ast.get_source_segment(code, node) or lines[node.lineno - 1]
                    if SENSITIVE_COMPARE_RE.search(segment) and not re.search(r'(?:==|!=)\s*(?:None|""|\'\'|0)\b|\b(?:None|""|\'\'|0)\s*(?:==|!=)|len\s*\(', segment):
                        _add(found, 'NON_CONSTANT_TIME_COMPARE', node.lineno, filename, lines)

            elif isinstance(node, ast.Call):
                name = symbol(node.func)
                low = name.lower()
                if any(k in low for k in ('hashlib.md5', 'hashlib.sha1', 'crypto.hash.md5', 'crypto.hash.sha', 'hashes.md5', 'hashes.sha1')):
                    _add(found, 'WEAK_HASH', node.lineno, filename, lines)
                if name == 'hashlib.new' and node.args:
                    alg = eval_const(node.args[0])
                    if isinstance(alg, str) and alg.lower() in ('md5', 'sha1', 'sha-1'):
                        _add(found, 'WEAK_HASH', node.lineno, filename, lines)

                def _unflagged_const(arg_node, flagged_set):
                    if isinstance(arg_node, ast.Name) and arg_node.id in flagged_set:
                        return False
                    if isinstance(arg_node, ast.Subscript) and isinstance(arg_node.value, ast.Name) and arg_node.value.id in flagged_set:
                        return False
                    return isinstance(eval_const(arg_node), (bytes, str))

                if name.endswith('AES.new') or name.endswith('SM4.new'):
                    modes = [symbol(a) for a in node.args[1:2]] + [
                        symbol(k.value) for k in node.keywords if k.arg == 'mode'
                    ]
                    if any('MODE_ECB' in m or m.endswith('.ECB') for m in modes):
                        _add(found, 'AES_ECB', node.lineno, filename, lines)
                    if node.args and _unflagged_const(node.args[0], flagged_key_vars):
                        _add(found, 'HARDCODED_KEY', node.lineno, filename, lines)
                    for kw in node.keywords:
                        if kw.arg == 'key' and _unflagged_const(kw.value, flagged_key_vars):
                            _add(found, 'HARDCODED_KEY', node.lineno, filename, lines)
                        if kw.arg in ('iv', 'nonce') and _unflagged_const(kw.value, flagged_iv_vars):
                            _add(found, 'STATIC_IV_NONCE', node.lineno, filename, lines)
                    if len(node.args) >= 3 and _unflagged_const(node.args[2], flagged_iv_vars):
                        _add(found, 'STATIC_IV_NONCE', node.lineno, filename, lines)

                if 'modes.ECB' in name:
                    _add(found, 'AES_ECB', node.lineno, filename, lines)
                if any(m in name for m in ('modes.CBC', 'modes.CTR', 'modes.CFB', 'modes.OFB', 'modes.GCM')):
                    if node.args and _unflagged_const(node.args[0], flagged_iv_vars):
                        _add(found, 'STATIC_IV_NONCE', node.lineno, filename, lines)
                if 'algorithms.AES' in name and node.args and _unflagged_const(node.args[0], flagged_key_vars):
                    _add(found, 'HARDCODED_KEY', node.lineno, filename, lines)

                if name in ('random.random', 'random.randint', 'random.randrange', 'random.choice',
                            'random.choices', 'random.sample', 'random.getrandbits', 'random.randbytes'):
                    _add(found, 'NONCRYPTO_RANDOM', node.lineno, filename, lines)

                if any(r in name for r in ('RSA.generate', 'rsa.generate_private_key')):
                    sizes = [eval_const(node.args[0])] if node.args else []
                    sizes += [eval_const(k.value) for k in node.keywords if k.arg in ('bits', 'key_size')]
                    if any(isinstance(s, int) and s < 2048 for s in sizes):
                        _add(found, 'SHORT_RSA', node.lineno, filename, lines)

                if name.startswith('requests.') or name.endswith('.get') or name.endswith('.post'):
                    if any(k.arg == 'verify' and eval_const(k.value) is False for k in node.keywords):
                        _add(found, 'TLS_VERIFY_DISABLED', node.lineno, filename, lines)
                if name == 'ssl._create_unverified_context':
                    _add(found, 'TLS_VERIFY_DISABLED', node.lineno, filename, lines)

                if 'pbkdf2_hmac' in name or 'PBKDF2HMAC' in name or 'PBKDF2' in name:
                    counts = [eval_const(node.args[3])] if len(node.args) > 3 else []
                    counts += [eval_const(k.value) for k in node.keywords if k.arg == 'iterations']
                    salts = [eval_const(node.args[2])] if len(node.args) > 2 else []
                    salts += [eval_const(k.value) for k in node.keywords if k.arg == 'salt']
                    if any(isinstance(c, int) and c < 10000 for c in counts) or any(isinstance(s, (bytes, str)) for s in salts):
                        _add(found, 'LOW_KDF_COST', node.lineno, filename, lines)

                if 'jwt.decode' in name or 'jwt.encode' in name:
                    for a in node.args[1:2]:
                        if isinstance(eval_const(a), (str, bytes)):
                            _add(found, 'HARDCODED_SECRET', node.lineno, filename, lines)
                    for kw in node.keywords:
                        if kw.arg == 'key' and isinstance(eval_const(kw.value), (str, bytes)):
                            _add(found, 'HARDCODED_SECRET', node.lineno, filename, lines)
                        if kw.arg == 'verify' and eval_const(kw.value) is False:
                            _add(found, 'JWT_NO_VERIFY', node.lineno, filename, lines)
                        if kw.arg == 'options' and isinstance(kw.value, ast.Dict):
                            for k_n, v_n in zip(kw.value.keys, kw.value.values):
                                if eval_const(k_n) == 'verify_signature' and eval_const(v_n) is False:
                                    _add(found, 'JWT_NO_VERIFY', node.lineno, filename, lines)
                        if kw.arg == 'algorithms':
                            src_seg = ast.get_source_segment(code, kw.value) or ''
                            if 'none' in src_seg.lower():
                                _add(found, 'JWT_NONE_ALG', node.lineno, filename, lines)

                if any(d in name for d in ('DES.new', 'DES3.new', 'ARC4.new', 'ARC2.new', 'Blowfish.new', 'TripleDES')):
                    _add(found, 'DEPRECATED_CIPHER', node.lineno, filename, lines)
                    _add(found, 'WEAK_CIPHER', node.lineno, filename, lines)

                if 'PKCS1_v1_5' in name or 'PKCS1v15' in name:
                    _add(found, 'RSA_PKCS1V15', node.lineno, filename, lines)

                if name == 'pow' and len(node.args) == 3:
                    _add(found, 'RSA_NO_PADDING', node.lineno, filename, lines)

    # Fallback / supplemental regex cues for Python (covers unparsed or dynamic idioms)
    _apply_regex_cues(code, filename, lines, found, lang='python')
    return sorted((v for v in found.values() if v['rule_id'] in valid_rules), key=lambda x: (x['line'], x['rule_id']))


def _retrieve_java(code, filename, valid_rules):
    """Java JCA/JSSE structural + constant-tracking retriever."""
    lines = code.splitlines()
    found = {}
    str_consts = {}
    int_consts = {}
    const_byte_vars = set()

    # Pass 1: collect file/method-level constants and static arrays
    for idx, line in enumerate(lines, 1):
        s = line.strip()
        if not s or _strip_comments_line(line):
            continue
        m_str = re.search(r'\bString\s+([A-Za-z_]\w*)\s*=\s*"([^"]*)"', s)
        if m_str:
            str_consts[m_str.group(1)] = m_str.group(2)
        m_int = re.search(r'\b(?:int|long)\s+([A-Za-z_]\w*)\s*=\s*(\d+)', s)
        if m_int:
            int_consts[m_int.group(1)] = int(m_int.group(2))
        m_bytes = re.search(r'\bbyte(?:\s*\[\s*\])?\s+([A-Za-z_]\w*)(?:\s*\[\s*\])?\s*=\s*(.+);', s)
        if m_bytes:
            vname, rhs = m_bytes.group(1), m_bytes.group(2).strip()
            if (rhs.startswith('{') or '.getBytes(' in rhs or re.match(r'^new\s+byte\s*\[', rhs)):
                const_byte_vars.add(vname)
        m_chars = re.search(r'\bchar\s*\[\s*\]\s*([A-Za-z_]\w*)\s*=\s*"([^"]*)"\.toCharArray', s)
        if m_chars:
            str_consts[m_chars.group(1)] = m_chars.group(2)

    # Pass 2: inspect JCA/JSSE APIs and TrustManager/HostnameVerifier blocks
    in_trust_mgr = False
    in_hostname_ver = False
    java_flagged_keys = set()
    java_flagged_ivs = set()
    for idx, line in enumerate(lines, 1):
        s = line.strip()
        if not s or _strip_comments_line(line):
            continue

        # Hardcoded credential/key/iv variable declarations (check first so call-sites don't double-flag)
        m_assign = re.search(r'(?:String|char\[\]|byte(?:\s*\[\s*\])?)\s+([A-Za-z_]\w*)(?:\s*\[\s*\])?\s*=\s*"([^"]+)"', s)
        if m_assign:
            vname, vlit = m_assign.group(1), m_assign.group(2)
            if SECRET_NAME_RE.search(vname):
                _add(found, 'HARDCODED_SECRET', idx, filename, lines, source='java_jca')
                java_flagged_keys.add(vname)
            elif KEY_NAME_RE.search(vname) and len(vlit) >= 8:
                _add(found, 'HARDCODED_KEY', idx, filename, lines, source='java_jca')
                java_flagged_keys.add(vname)
            elif IV_NAME_RE.search(vname) and len(vlit) >= 8:
                _add(found, 'STATIC_IV_NONCE', idx, filename, lines, source='java_jca')
                java_flagged_ivs.add(vname)

        # Cipher.getInstance(...) / KeyGenerator.getInstance(...)
        for m in re.finditer(r'(?:Cipher|KeyGenerator)\.getInstance\s*\(\s*([^,\)]+)', s):
            arg = m.group(1).strip()
            val = arg.strip('"') if arg.startswith('"') else str_consts.get(arg, '')
            vlow = val.lower()
            if vlow == 'aes' or '/ecb/' in vlow or vlow.endswith('/ecb') or vlow == 'sm4':
                _add(found, 'AES_ECB', idx, filename, lines, source='java_jca')
            if re.search(r'(?:^|[/\-_])(desede|3des|des|rc4|arcfour|rc2|blowfish|idea)(?:$|[/\-_])', vlow) and 'aes' not in vlow and 'sm4' not in vlow:
                _add(found, 'DEPRECATED_CIPHER', idx, filename, lines, source='java_jca')
                if vlow == 'des' or vlow.startswith('des/'):
                    _add(found, 'WEAK_CIPHER', idx, filename, lines, source='java_jca')
            if 'rsa' in vlow and 'nopadding' in vlow:
                _add(found, 'RSA_NO_PADDING', idx, filename, lines, source='java_jca')
            if 'rsa' in vlow and 'pkcs1padding' in vlow:
                _add(found, 'RSA_PKCS1V15', idx, filename, lines, source='java_jca')

        # MessageDigest / Mac / DigestUtils
        for m in re.finditer(r'(?:MessageDigest|Mac)\.getInstance\s*\(\s*([^,\)]+)', s):
            arg = m.group(1).strip()
            val = arg.strip('"') if arg.startswith('"') else str_consts.get(arg, '')
            if re.search(r'\b(?:md[245]|sha-?1|hmacmd5|hmacsha1)\b', val, re.I):
                _add(found, 'WEAK_HASH', idx, filename, lines, source='java_jca')
        if re.search(r'DigestUtils\.(?:md5|sha1|sha)(?:Hex)?\s*\(', s, re.I):
            _add(found, 'WEAK_HASH', idx, filename, lines, source='java_jca')

        # SecretKeySpec(keyBytes, ...)
        m_sks = re.search(r'new\s+SecretKeySpec\s*\(\s*([^,]+),', s)
        if m_sks:
            arg = m_sks.group(1).strip()
            base_var = arg.split('.')[0].strip()
            if base_var not in java_flagged_keys and ('.getBytes' in arg or arg in const_byte_vars or 'copyOf' in arg or '"' in arg):
                _add(found, 'HARDCODED_KEY', idx, filename, lines, source='java_jca')

        # IvParameterSpec(ivBytes)
        m_iv = re.search(r'new\s+IvParameterSpec\s*\(\s*([^\)]+)\)', s)
        if m_iv:
            arg = m_iv.group(1).strip()
            base_var = arg.split('.')[0].strip()
            if base_var not in java_flagged_ivs and ('.getBytes' in arg or arg in const_byte_vars or 'new byte' in arg or '"' in arg):
                _add(found, 'STATIC_IV_NONCE', idx, filename, lines, source='java_jca')

        # PBEParameterSpec / PBEKeySpec
        m_pbe = re.search(r'new\s+PBE(?:Parameter|Key)Spec\s*\(([^\)]+)\)', s)
        if m_pbe:
            parts = [p.strip() for p in m_pbe.group(1).split(',')]
            if parts and ('toCharArray' in parts[0] or '"' in parts[0] or parts[0] in str_consts):
                _add(found, 'HARDCODED_SECRET', idx, filename, lines, source='java_jca')
            for p in parts:
                if p.isdigit() and int(p) < 10000:
                    _add(found, 'LOW_KDF_COST', idx, filename, lines, source='java_jca')
                elif p in int_consts and int_consts[p] < 10000:
                    _add(found, 'LOW_KDF_COST', idx, filename, lines, source='java_jca')
                elif p in const_byte_vars or '.getBytes' in p:
                    _add(found, 'LOW_KDF_COST', idx, filename, lines, source='java_jca')

        # KeyStore.load(stream, pwd)
        if re.search(r'\.load\s*\([^,]+,\s*(?:"[^"]*"\.toCharArray\(\)|[A-Za-z_]\w*)', s):
            if '"' in s or any(k in s for k in str_consts):
                _add(found, 'HARDCODED_SECRET', idx, filename, lines, source='java_jca')

        # Short RSA
        m_rsa = re.search(r'\.initialize\s*\(\s*(\d+)\s*\)', s)
        if m_rsa and int(m_rsa.group(1)) < 2048:
            _add(found, 'SHORT_RSA', idx, filename, lines, source='java_jca')

        # Predictable PRNG / fixed SecureRandom seed
        if re.search(r'\bnew\s+(?:java\.util\.)?Random\s*\(|\bMath\.random\s*\(|\.setSeed\s*\(|new\s+SecureRandom\s*\(\s*[^)\s]+', s):
            _add(found, 'NONCRYPTO_RANDOM', idx, filename, lines, source='java_jca')

        # SSL / TLS TrustManager / HostnameVerifier / SSLContext / http
        if 'X509TrustManager' in s or 'TrustManager' in s:
            in_trust_mgr = True
        if 'HostnameVerifier' in s:
            in_hostname_ver = True
        if in_trust_mgr and re.search(r'check(?:Server|Client)Trusted|getAcceptedIssuers', s):
            _add(found, 'TLS_VERIFY_DISABLED', idx, filename, lines, source='java_jsse')
        if in_hostname_ver and re.search(r'return\s+true\s*;', s):
            _add(found, 'TLS_VERIFY_DISABLED', idx, filename, lines, source='java_jsse')
        if re.search(r'ALLOW_ALL_HOSTNAME_VERIFIER|NoopHostnameVerifier|setHostnameVerifier', s):
            _add(found, 'TLS_VERIFY_DISABLED', idx, filename, lines, source='java_jsse')
        if re.search(r'SSLSocketFactory\.getDefault\s*\(', s) and 'setEndpointIdentificationAlgorithm' not in code:
            _add(found, 'TLS_VERIFY_DISABLED', idx, filename, lines, source='java_jsse')

        m_ssl = re.search(r'SSLContext\.getInstance\s*\(\s*"([^"]+)"', s)
        if m_ssl and re.search(r'^(?:SSL|SSLv2|SSLv3|TLSv1|TLSv1\.1)$', m_ssl.group(1), re.I):
            _add(found, 'OBSOLETE_TLS', idx, filename, lines, source='java_jsse')
        if re.search(r'"http://(?!localhost|127\.0\.0\.1)', s, re.I):
            _add(found, 'OBSOLETE_TLS', idx, filename, lines, source='java_jsse')

        # Non-constant-time comparison (skip null/empty checks)
        if (re.search(r'(?:\.equals\s*\(|Arrays\.equals\s*\(|==|!=)', s)
                and SENSITIVE_COMPARE_RE.search(s)
                and not re.search(r'(?:==|!=)\s*(?:null|""|\'\')|\b(?:null)\s*(?:==|!=)|\.isEmpty\s*\(|\.length\s*\(\)\s*==', s)):
            _add(found, 'NON_CONSTANT_TIME_COMPARE', idx, filename, lines, source='java_jca')

    _apply_regex_cues(code, filename, lines, found, lang='java')
    return sorted((v for v in found.values() if v['rule_id'] in valid_rules), key=lambda x: (x['line'], x['rule_id']))


GENERIC_CUES = {
    'WEAK_HASH': r'\b(?:md[245]|sha1|sha-1|createHash\(["\'](?:md5|sha1)|EVP_(?:md5|sha1)|hmacmd5|hmacsha1)\b',
    'AES_ECB': r'\b(?:MODE_ECB|AES/ECB|aes-\d+-ecb|SM4/ECB|EVP_aes_\d+_ecb)\b',
    'STATIC_IV_NONCE': r'\b\w*(?:iv|nonce|initialization_vector)\w*\s*[:=]\s*(?:b?["\']|Buffer\.from\(|bytes\.fromhex\()',
    'NONCRYPTO_RANDOM': r'\b(?:random\.(?:random|randint|choice|choices|getrandbits)|Math\.random\s*\(|new\s+(?:java\.util\.)?Random\s*\()',
    'SHORT_RSA': r'\b(?:RSA\.generate|generate_private_key|GenerateKey|\.initialize)\s*\(',
    'TLS_VERIFY_DISABLED': r'\b(?:verify\s*=\s*False|InsecureSkipVerify\s*:\s*true|rejectUnauthorized\s*:\s*false|_create_unverified_context|CERT_NONE|SSL_VERIFY_NONE)\b',
    'LOW_KDF_COST': r'\b(?:pbkdf2(?:_hmac)?|scrypt|argon2|PBEKeySpec|PBEParameterSpec)\b',
    'HARDCODED_KEY': r'''\b\w*(?:aes|hmac|enc|secret|cipher|signing)?_?key\w*\s*=\s*(?:b?["']|bytes\.fromhex\()''',
    'HARDCODED_SECRET': r'''\b\w*(?:password|passwd|secret|api_key|auth_token|signing_key)\w*\s*=\s*b?["']''',
    'NON_CONSTANT_TIME_COMPARE': r'(?:==|!=|\.equals\(|Arrays\.equals\()',
    'JWT_NONE_ALG': r'\b(?:jwt\.decode|algorithms\s*=|alg\s*:|get_unverified_header)\b',
    'JWT_NO_VERIFY': r'jwt\.decode\s*\(|\bverify_signature\b',
    'RSA_NO_PADDING': r'NoPadding|RSA_NO_PADDING|\bRSA/ECB/NoPadding\b',
    'RSA_PKCS1V15': r'PKCS1[_v.]*15|PKCS1Padding|PKCS1v15',
    'OBSOLETE_TLS': r'SSLv[23]|TLSv1(?:[._]1)?\b|PROTOCOL_TLSv1|"http://(?!localhost|127\.0\.0\.1)',
    'DEPRECATED_CIPHER': r'\b(?:DES3?|DESede|ARC[24]|RC[24]|ARCFOUR|Blowfish|TripleDES|crypto/des|EVP_des|EVP_rc4)\b',
    'WEAK_CIPHER': r'\b(?:DES3?|DESede|ARC[24]|RC[24]|ARCFOUR|Blowfish|TripleDES)\b',
}


def _apply_regex_cues(code, filename, lines, found, lang='generic'):
    for idx, line in enumerate(lines, 1):
        if _strip_comments_line(line):
            continue
        for rule_id, pattern in GENERIC_CUES.items():
            if rule_id == 'NON_CONSTANT_TIME_COMPARE':
                if not SENSITIVE_COMPARE_RE.search(line):
                    continue
                if re.search(r'(?:==|!=|===|!==)\s*(?:null|undefined|None|""|\'\'|0)\b|\b(?:null|undefined|None)\s*(?:==|!=|===|!==)|\.isEmpty\s*\(', line):
                    continue
            if re.search(pattern, line, re.I):
                _add(found, rule_id, idx, filename, lines, source=f'{lang}_cue')


def _add_cand(found, rule_id, lineno, lines, source, detail=None):
    if lineno < 1 or lineno > len(lines):
        return
    key = (rule_id, lineno)
    existing = found.get(key)
    if existing is not None:
        if detail and not existing.get('detail'):
            existing['detail'] = detail
        return
    entry = {
        'rule_id': rule_id,
        'line': lineno,
        'evidence': lines[lineno - 1].strip(),
        'source': source,
    }
    if detail:
        entry['detail'] = detail
    found[key] = entry


def _strip_c_comments_lines(code):
    """Strip // and /* ... */ outside strings while keeping exact 1:1 line count."""
    out = []
    n = len(code)
    i = 0
    in_line = False
    in_block = False
    quote = None
    in_text_block = False
    while i < n:
        ch = code[i]
        if ch == '\r':
            i += 1
            continue
        if in_line:
            if ch == '\n':
                in_line = False
                out.append(ch)
            i += 1
            continue
        if in_block:
            if ch == '*' and i + 1 < n and code[i + 1] == '/':
                in_block = False
                i += 2
                continue
            if ch == '\n':
                out.append(ch)
            i += 1
            continue
        if in_text_block:
            out.append(ch)
            if ch == '"' and code[i:i + 3] == '"""':
                out.append('""')
                in_text_block = False
                i += 3
                continue
            i += 1
            continue
        if quote is not None:
            out.append(ch)
            if ch == '\n' and quote != '`':
                quote = None
            elif ch == '\\' and quote != '`' and i + 1 < n:
                i += 1
                out.append(code[i])
            elif ch == quote:
                quote = None
            i += 1
            continue
        if ch == '/' and i + 1 < n and code[i + 1] == '/':
            in_line = True
            i += 2
            continue
        if ch == '/' and i + 1 < n and code[i + 1] == '*':
            in_block = True
            i += 2
            continue
        if ch == '"' and code[i:i + 3] == '"""':
            out.append('"""')
            in_text_block = True
            i += 3
            continue
        if ch in ('"', "'", '`'):
            quote = ch
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return ''.join(out).split('\n')


def _py_dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _py_dotted(node.value)
        return f'{base}.{node.attr}' if base else node.attr
    return ''


def _eval_py_const(node, env=None):
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes, int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_py_const(node.operand, env)
        if isinstance(v, (int, float)):
            return -v
    if isinstance(node, ast.Name) and env and node.id in env:
        return env[node.id]
    if isinstance(node, ast.Attribute) and env:
        d = _py_dotted(node)
        if d in env:
            return env[d]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        left = _eval_py_const(node.left, env)
        right = _eval_py_const(node.right, env)
        if isinstance(left, (bytes, str)) and isinstance(right, int) and 0 < right <= 4096:
            return left * right
        if isinstance(right, (bytes, str)) and isinstance(left, int) and 0 < left <= 4096:
            return right * left
        if isinstance(left, list) and isinstance(right, int) and 0 < right <= 4096:
            return left * right
    if isinstance(node, ast.List):
        items = [_eval_py_const(elt, env) for elt in node.elts]
        if items and all(isinstance(x, int) and 0 <= x <= 255 for x in items):
            return items
    if isinstance(node, ast.Call):
        d = _py_dotted(node.func)
        if d in ('bytes', 'bytearray') and len(node.args) == 1:
            arg = _eval_py_const(node.args[0], env)
            if isinstance(arg, int) and 0 < arg <= 4096:
                return b'\x00' * arg
            if isinstance(arg, list) and all(isinstance(x, int) and 0 <= x <= 255 for x in arg):
                return bytes(arg)
        if d in ('bytes.fromhex', 'bytearray.fromhex') and len(node.args) == 1:
            arg = _eval_py_const(node.args[0], env)
            if isinstance(arg, str):
                try:
                    return bytes.fromhex(arg)
                except ValueError:
                    return None
        if isinstance(node.func, ast.Attribute) and node.func.attr == 'encode' and not node.args:
            recv = _eval_py_const(node.func.value, env)
            if isinstance(recv, str):
                return recv.encode('utf-8')
    return None


def _parse_int_token(tok, env):
    t = tok.strip()
    if t in env and isinstance(env[t], int):
        return env[t]
    m = re.fullmatch(r'(\d+)[Ll]?', t)
    if m:
        return int(m.group(1))
    m_mul = re.fullmatch(r'(\d+)\s*\*\s*(\d+)', t)
    if m_mul:
        return int(m_mul.group(1)) * int(m_mul.group(2))
    return None


def extract_workspace_constants(file_contents):
    """Extract constant declarations across workspace files for cross-file resolution."""
    ext_consts = {}
    short_counts = {}
    raw_entries = []

    for rel, code in sorted(file_contents.items()):
        p = Path(rel)
        ext = p.suffix.lower()
        stem = p.stem
        mod = rel[:-len(p.suffix)].replace('/', '.') if p.suffix else rel.replace('/', '.')
        pkg = p.parent.name if p.parent != Path('.') else stem
        lines = code.splitlines()

        if ext == '.py':
            try:
                tree = ast.parse(code, filename=rel)
            except SyntaxError:
                tree = None
            if tree is not None:
                local_env = {}
                for node in ast.walk(tree):
                    targets = []
                    val_node = None
                    if isinstance(node, ast.Assign):
                        targets = node.targets
                        val_node = node.value
                    elif isinstance(node, ast.AnnAssign) and node.value is not None:
                        targets = [node.target]
                        val_node = node.value
                    if val_node is None:
                        continue
                    val = _eval_py_const(val_node, local_env)
                    if isinstance(val, (str, bytes, int)) and not isinstance(val, bool):
                        for tgt in targets:
                            if isinstance(tgt, ast.Name):
                                local_env[tgt.id] = val
                                raw_entries.append((tgt.id, [f'{stem}.{tgt.id}', f'{mod}.{tgt.id}'], {
                                    'value': val, 'file': rel, 'line': node.lineno, 'name': tgt.id,
                                    'evidence': lines[node.lineno - 1].strip() if 1 <= node.lineno <= len(lines) else '',
                                }))
        else:
            cleaned = _strip_c_comments_lines(code)
            for idx, ln in enumerate(cleaned, 1):
                if ext == '.java':
                    m = re.search(r'\b(?:static\s+final|final\s+static|private\s+static\s+final|public\s+static\s+final)\s+(String|byte\[\]|char\[\]|int|long)\s+([A-Za-z_]\w*)\s*=\s*(.+?);', ln)
                    if m:
                        typ, name, rhs = m.group(1), m.group(2), m.group(3).strip()
                        val = None
                        if typ == 'String' and rhs.startswith('"') and rhs.endswith('"'):
                            val = rhs[1:-1]
                        elif typ == 'byte[]':
                            sm = re.match(r'^"([^"]*)"\.getBytes\b', rhs)
                            if sm:
                                val = sm.group(1).encode('utf-8')
                            elif rhs.startswith('{') or rhs.startswith('new byte[]{'):
                                val = rhs
                        elif typ == 'char[]':
                            sm = re.match(r'^"([^"]*)"\.toCharArray\s*\(\)', rhs)
                            if sm:
                                val = sm.group(1)
                            elif rhs.startswith('{') or rhs.startswith('new char[]{'):
                                val = rhs
                        elif typ in ('int', 'long'):
                            val = _parse_int_token(rhs, {})
                        if val is not None:
                            raw_entries.append((name, [f'{stem}.{name}', f'{pkg}.{name}'], {
                                'value': val, 'file': rel, 'line': idx, 'name': name, 'evidence': lines[idx - 1].strip(),
                            }))
                elif ext in ('.js', '.ts'):
                    m = re.match(r'^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_]\w*)\s*(?::\s*[^=]+)?=\s*(.+?);?\s*$', ln)
                    if m:
                        name, rhs = m.group(1), m.group(2).strip()
                        val = None
                        sm = re.match(r'^[\'"]([^\'"]+)[\'"]$', rhs)
                        bm = re.match(r'^Buffer\.from\(\s*[\'"]([^\'"]+)[\'"]', rhs)
                        ba = re.match(r'^Buffer\.alloc\(\s*(\d+)', rhs)
                        if sm:
                            val = sm.group(1)
                        elif bm:
                            val = bm.group(1).encode('utf-8')
                        elif ba:
                            val = b'\x00' * min(4096, int(ba.group(1)))
                        else:
                            val = _parse_int_token(rhs, {})
                        if val is not None:
                            raw_entries.append((name, [f'{stem}.{name}', f'{mod}.{name}'], {
                                'value': val, 'file': rel, 'line': idx, 'name': name, 'evidence': lines[idx - 1].strip(),
                            }))
                elif ext == '.go':
                    m = re.match(r'^\s*(?:const|var)\s+([A-Za-z_]\w*)(?:\s+\S+)?\s*=\s*(.+?)\s*$', ln)
                    if m:
                        name, rhs = m.group(1), m.group(2).strip()
                        val = None
                        sm = re.match(r'^["`]([^"`]+)["`]$', rhs)
                        bm = re.match(r'^\[\]byte\(\s*["`]([^"`]+)["`]\s*\)$', rhs)
                        if sm:
                            val = sm.group(1)
                        elif bm:
                            val = bm.group(1).encode('utf-8')
                        else:
                            val = _parse_int_token(rhs, {})
                        if val is not None:
                            raw_entries.append((name, [f'{pkg}.{name}', f'{stem}.{name}'], {
                                'value': val, 'file': rel, 'line': idx, 'name': name, 'evidence': lines[idx - 1].strip(),
                            }))

    for short_name, _, _ in raw_entries:
        short_counts[short_name] = short_counts.get(short_name, 0) + 1
    for short_name, qual_names, info in raw_entries:
        for q in qual_names:
            ext_consts[q] = info
        if short_counts.get(short_name, 0) == 1:
            ext_consts[short_name] = info
    return ext_consts


def _resolve_ext_var(node, import_aliases, local_consts, external_consts):
    if isinstance(node, ast.Name):
        if node.id in local_consts:
            return None
        if node.id in import_aliases and external_consts:
            alias_target = import_aliases[node.id]
            if alias_target in external_consts:
                return external_consts[alias_target]
        if external_consts and node.id in external_consts:
            return external_consts[node.id]
    elif isinstance(node, ast.Attribute):
        d = _py_dotted(node)
        if '.' in d and external_consts:
            head, rest = d.split('.', 1)
            mapped = import_aliases.get(head, head)
            cand_key = f'{mapped}.{rest}'
            if cand_key in external_consts:
                return external_consts[cand_key]
            if d in external_consts:
                return external_consts[d]
    return None


def _augment_python_ast_candidates(code, filename, lines, found, external_consts=None):
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError:
        return
    ext_map = external_consts or {}
    import_aliases = {}
    local_consts = {}
    iv_def_lines = {}
    iv_re = re.compile(r'(?:^|_)(?:iv|nonce|init_vec|ctr)(?:$|_)', re.IGNORECASE)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                import_aliases[al.asname or al.name.split('.')[0]] = al.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for al in node.names:
                import_aliases[al.asname or al.name] = f'{node.module}.{al.name}'

    for node in ast.walk(tree):
        targets = []
        val_node = None
        if isinstance(node, ast.Assign):
            targets = node.targets
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
            val_node = node.value
        if val_node is not None:
            val = _eval_py_const(val_node, local_consts)
            if isinstance(val, (str, bytes, int)) and not isinstance(val, bool):
                for tgt in targets:
                    if isinstance(tgt, ast.Name):
                        local_consts[tgt.id] = val
                        if isinstance(val, (str, bytes)) and len(val) >= 8 and iv_re.search(tgt.id):
                            _add_cand(found, 'STATIC_IV_NONCE', node.lineno, lines, 'python_ast_ext')
                            iv_def_lines[tgt.id] = node.lineno
                        elif ('STATIC_IV_NONCE', node.lineno) in found:
                            iv_def_lines[tgt.id] = node.lineno

    def already_flagged_local_iv(arg_node):
        if isinstance(arg_node, ast.Name) and arg_node.id in iv_def_lines:
            return ('STATIC_IV_NONCE', iv_def_lines[arg_node.id]) in found
        return False

    def resolve_val_and_origin(node):
        v = _eval_py_const(node, local_consts)
        if v is not None:
            return v, None
        info = _resolve_ext_var(node, import_aliases, local_consts, ext_map)
        if info is not None:
            return info['value'], info
        return None, None

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        d = _py_dotted(node.func)
        kw = {k.arg: k.value for k in node.keywords if k.arg}

        if d in ('AES.new', 'CryptSM4.crypt_ecb', 'sm4.crypt_ecb') or d.endswith('.crypt_ecb'):
            if 'crypt_ecb' in d:
                _add_cand(found, 'AES_ECB', node.lineno, lines, 'python_ast_ext',
                          detail='SM4 ECB mode lacks semantic security; prefer SM4-CBC/GCM with random IV')
            if d == 'AES.new':
                if node.args:
                    kval, kinfo = resolve_val_and_origin(node.args[0])
                    if kinfo and isinstance(kval, (str, bytes)) and len(kval) >= 8:
                        _add_cand(found, 'HARDCODED_KEY', node.lineno, lines, 'cross_file_const',
                                  detail=f"Cross-file constant '{kinfo['name']}' defined at {kinfo['file']}:{kinfo['line']}: {kinfo['evidence']}")
                iv_node = kw.get('iv') or kw.get('nonce') or (node.args[2] if len(node.args) >= 3 else None)
                if iv_node is not None and not already_flagged_local_iv(iv_node):
                    ival, iinfo = resolve_val_and_origin(iv_node)
                    if isinstance(ival, (str, bytes)) and len(ival) >= 8:
                        det = (f"Cross-file constant '{iinfo['name']}' defined at {iinfo['file']}:{iinfo['line']}: {iinfo['evidence']}"
                               if iinfo else f'Static IV/nonce expression length={len(ival)}')
                        _add_cand(found, 'STATIC_IV_NONCE', node.lineno, lines,
                                  'cross_file_const' if iinfo else 'python_ast_ext', detail=det)

        if d == 'Cipher' or d.endswith('.Cipher'):
            if len(node.args) >= 1 and isinstance(node.args[0], ast.Call) and node.args[0].args:
                kval, kinfo = resolve_val_and_origin(node.args[0].args[0])
                if kinfo and isinstance(kval, (str, bytes)) and len(kval) >= 8:
                    _add_cand(found, 'HARDCODED_KEY', node.lineno, lines, 'cross_file_const',
                              detail=f"Cross-file constant '{kinfo['name']}' defined at {kinfo['file']}:{kinfo['line']}: {kinfo['evidence']}")
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Call):
                md = _py_dotted(node.args[1].func)
                if md.endswith('ECB'):
                    _add_cand(found, 'AES_ECB', node.lineno, lines, 'python_ast_ext')
                elif any(md.endswith(x) for x in ('CBC', 'CTR', 'CFB', 'OFB', 'GCM')) and node.args[1].args:
                    iv_c = node.args[1].args[0]
                    if not already_flagged_local_iv(iv_c):
                        ival, iinfo = resolve_val_and_origin(iv_c)
                        if isinstance(ival, (str, bytes)) and len(ival) >= 8:
                            det = (f"Cross-file constant '{iinfo['name']}' defined at {iinfo['file']}:{iinfo['line']}"
                                   if iinfo else f'Static IV/nonce passed to {md}')
                            _add_cand(found, 'STATIC_IV_NONCE', node.lineno, lines,
                                      'cross_file_const' if iinfo else 'python_ast_ext', detail=det)

        if d.endswith('.encrypt') or d.endswith('.encrypt_into'):
            if node.args and not already_flagged_local_iv(node.args[0]):
                ival, iinfo = resolve_val_and_origin(node.args[0])
                if isinstance(ival, (str, bytes)) and len(ival) >= 8 and ('nonce' in ast.unparse(node.args[0]).lower() or 'iv' in ast.unparse(node.args[0]).lower() or isinstance(node.args[0], ast.Constant)):
                    det = (f"Cross-file constant '{iinfo['name']}' defined at {iinfo['file']}:{iinfo['line']}"
                           if iinfo else 'Constant nonce passed to AEAD encrypt')
                    _add_cand(found, 'STATIC_IV_NONCE', node.lineno, lines,
                              'cross_file_const' if iinfo else 'python_ast_ext', detail=det)

        if d in ('hashlib.pbkdf2_hmac', 'pbkdf2_hmac', 'PBKDF2HMAC', 'PBKDF2'):
            it_node = kw.get('iterations') or kw.get('count') or (node.args[3] if d.endswith('pbkdf2_hmac') and len(node.args) >= 4 else None)
            if it_node is not None:
                iters, itinfo = resolve_val_and_origin(it_node)
                if isinstance(iters, int) and iters < 100000:
                    det = f'PBKDF2 iterations={iters} < 100000'
                    if itinfo:
                        det += f" (cross-file '{itinfo['name']}' at {itinfo['file']}:{itinfo['line']})"
                    _add_cand(found, 'LOW_KDF_COST', node.lineno, lines,
                              'cross_file_const' if itinfo else 'python_ast_ext', detail=det)

        if d in ('hashlib.scrypt', 'scrypt', 'Scrypt'):
            n_node = kw.get('n')
            if n_node is not None:
                nval, ninfo = resolve_val_and_origin(n_node)
                if isinstance(nval, int) and nval < 16384:
                    _add_cand(found, 'LOW_KDF_COST', node.lineno, lines, 'python_ast_ext',
                              detail=f'scrypt N={nval} < 16384')

        if d in ('bcrypt.gensalt', 'gensalt'):
            r_node = kw.get('rounds') or (node.args[0] if node.args else None)
            if r_node is not None:
                rval, _ = resolve_val_and_origin(r_node)
                if isinstance(rval, int) and rval < 10:
                    _add_cand(found, 'LOW_KDF_COST', node.lineno, lines, 'python_ast_ext',
                              detail=f'bcrypt rounds={rval} < 10')

        if d in ('hmac.new', 'hmac.HMAC', 'jwt.encode', 'jwt.decode'):
            key_arg_idx = 0 if 'hmac' in d else 1
            knode = kw.get('key') or (node.args[key_arg_idx] if len(node.args) > key_arg_idx else None)
            if knode is not None:
                kval, kinfo = resolve_val_and_origin(knode)
                if kinfo and isinstance(kval, (str, bytes)) and len(kval) >= 4:
                    _add_cand(found, 'HARDCODED_KEY', node.lineno, lines, 'cross_file_const',
                              detail=f"Cross-file constant '{kinfo['name']}' defined at {kinfo['file']}:{kinfo['line']}: {kinfo['evidence']}")
                elif 'jwt.encode' in d and isinstance(kval, (str, bytes)) and len(kval) >= 4 and isinstance(knode, ast.Constant):
                    _add_cand(found, 'HARDCODED_KEY', node.lineno, lines, 'python_ast_ext')

        if d in ('jwt.encode', 'jwt.decode'):
            alg_node = kw.get('algorithm')
            algs_node = kw.get('algorithms')
            if alg_node is not None and str(_eval_py_const(alg_node, local_consts) or '').lower() == 'none':
                _add_cand(found, 'JWT_NONE_ALG', node.lineno, lines, 'python_ast_ext')
            if isinstance(algs_node, (ast.List, ast.Tuple, ast.Set)):
                vals = [str(_eval_py_const(x, local_consts) or '').lower() for x in algs_node.elts]
                if 'none' in vals:
                    _add_cand(found, 'JWT_NONE_ALG', node.lineno, lines, 'python_ast_ext')
            ver_node = kw.get('verify')
            opt_node = kw.get('options')
            if ver_node is not None and isinstance(ver_node, ast.Constant) and ver_node.value is False:
                _add_cand(found, 'JWT_NO_VERIFY', node.lineno, lines, 'python_ast_ext')
            elif isinstance(opt_node, ast.Dict):
                for dk, dv in zip(opt_node.keys, opt_node.values):
                    if isinstance(dk, ast.Constant) and dk.value == 'verify_signature' and isinstance(dv, ast.Constant) and dv.value is False:
                        _add_cand(found, 'JWT_NO_VERIFY', node.lineno, lines, 'python_ast_ext')

    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and re.search(r'(?:enc|dec|crypt|cipher|seal|mask|xor)', fn.name, re.IGNORECASE):
            has_xor = any(isinstance(sub, (ast.BitXor, ast.AugAssign)) and (isinstance(sub, ast.BitXor) or isinstance(sub.op, ast.BitXor)) for sub in ast.walk(fn))
            uses_key = any(isinstance(sub, ast.Subscript) for sub in ast.walk(fn))
            if has_xor and uses_key:
                _add_cand(found, 'WEAK_CIPHER', fn.lineno, lines, 'python_ast_ext', detail='Custom repeating-key XOR cipher')

    # Prune spurious same-line artifacts across Python cues
    for (rid, ln) in list(found):
        line_low = lines[ln - 1].lower() if 1 <= ln <= len(lines) else ''
        if rid == 'WEAK_CIPHER' and ('DEPRECATED_CIPHER', ln) in found and re.search(r'\b(?:arc4|rc4|des3|tripledes)\b', line_low):
            del found[(rid, ln)]
        elif rid == 'JWT_NONE_ALG' and ('JWT_NO_VERIFY', ln) in found and 'none' not in line_low:
            del found[(rid, ln)]
        elif rid == 'HARDCODED_SECRET' and ('JWT_NONE_ALG', ln) in found and ('""' in line_low or "''" in line_low):
            del found[(rid, ln)]


def _augment_java_candidates(code, filename, lines, found, external_consts=None):
    cleaned = _strip_c_comments_lines(code)
    ext_map = external_consts or {}
    byte_consts = {}
    char_consts = {}
    int_consts = {}

    for idx, ln in enumerate(cleaned, 1):
        mb = re.search(r'\bbyte\[\]\s+([A-Za-z_]\w*)\s*=\s*(.+?);', ln)
        if mb:
            name, rhs = mb.group(1), mb.group(2).strip()
            if '.getBytes' in rhs or rhs.startswith('{') or rhs.startswith('new byte[]{'):
                byte_consts[name] = (idx, rhs)
        mc = re.search(r'\bchar\[\]\s+([A-Za-z_]\w*)\s*=\s*(.+?);', ln)
        if mc:
            name, rhs = mc.group(1), mc.group(2).strip()
            if '.toCharArray' in rhs or rhs.startswith('{') or rhs.startswith('new char[]{'):
                char_consts[name] = (idx, rhs)
        mi = re.search(r'\b(?:int|long)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);', ln)
        if mi:
            iv = _parse_int_token(mi.group(2), int_consts)
            if iv is not None:
                int_consts[mi.group(1)] = iv

    def ext_lookup(expr):
        e = expr.strip()
        return ext_map.get(e) or ext_map.get(e.split('.')[-1] if '.' in e else e)

    for idx, ln in enumerate(cleaned, 1):
        # IvParameterSpec / GCMParameterSpec
        m_iv = re.search(r'new\s+(?:IvParameterSpec|GCMParameterSpec)\s*\(([^;)]+)\)', ln)
        if m_iv:
            arg = m_iv.group(1).split(',')[-1].strip()
            ei = ext_lookup(arg)
            already_def = arg in byte_consts and ('STATIC_IV_NONCE', byte_consts[arg][0]) in found
            if not already_def and (arg in byte_consts or '.getBytes' in arg or 'new byte[]{' in arg or ei):
                det = (f"Cross-file constant '{ei['name']}' defined at {ei['file']}:{ei['line']}"
                       if ei else f'Static IV/nonce {arg}')
                _add_cand(found, 'STATIC_IV_NONCE', idx, lines, 'cross_file_const' if ei else 'java_ast_ext', detail=det)

        # SecretKeySpec with cross-file constant
        m_sk = re.search(r'new\s+SecretKeySpec\s*\(\s*([^,)]+)', ln)
        if m_sk:
            arg = m_sk.group(1).strip()
            ei = ext_lookup(arg)
            if ei:
                _add_cand(found, 'HARDCODED_KEY', idx, lines, 'cross_file_const',
                          detail=f"Cross-file constant '{ei['name']}' defined at {ei['file']}:{ei['line']}")

        # PBEKeySpec(pwd, salt, iter, ...)
        m_pbe = re.search(r'new\s+PBEKeySpec\s*\(([^;)]+)\)', ln)
        if m_pbe:
            parts = [p.strip() for p in m_pbe.group(1).split(',')]
            if len(parts) >= 1:
                pwd = parts[0]
                ei = ext_lookup(pwd)
                if '.toCharArray' in pwd or 'new char[]{' in pwd or pwd in char_consts or ei:
                    _add_cand(found, 'HARDCODED_SECRET', idx, lines, 'java_pbe',
                              detail=f'Hardcoded PBE password {pwd}')
            if len(parts) >= 2:
                salt = parts[1]
                ei = ext_lookup(salt)
                if '.getBytes' in salt or 'new byte[]{' in salt or salt in byte_consts or ei:
                    _add_cand(found, 'STATIC_IV_NONCE', idx, lines, 'java_pbe',
                              detail=f'Static PBE salt {salt}')
            if len(parts) >= 3:
                it_tok = parts[2]
                ival = _parse_int_token(it_tok, int_consts)
                ei = None if ival is not None else ext_lookup(it_tok)
                if ei and isinstance(ei.get('value'), int):
                    ival = ei['value']
                if isinstance(ival, int) and ival < 100000:
                    _add_cand(found, 'LOW_KDF_COST', idx, lines, 'java_pbe',
                              detail=f'PBEKeySpec iterations={ival} < 100000')

        # Predictable SecureRandom seed
        m_seed = re.search(r'\b\w+\.setSeed\s*\(\s*([^)]+)\)', ln)
        if m_seed:
            arg = m_seed.group(1).strip()
            if arg in byte_consts or arg in int_consts or '.getBytes' in arg or re.fullmatch(r'(?:\d+[Ll]?|"[^"]*")', arg) or ext_lookup(arg):
                _add_cand(found, 'NONCRYPTO_RANDOM', idx, lines, 'java_seed',
                          detail=f'Static seed passed to PRNG setSeed({arg})')

        # RSA padding in Java
        if re.search(r'Cipher\.getInstance\s*\(\s*"[^"]*RSA[^"]*NoPadding[^"]*"', ln, re.IGNORECASE):
            _add_cand(found, 'RSA_NO_PADDING', idx, lines, 'java_jca')
        elif re.search(r'Cipher\.getInstance\s*\(\s*"(?:RSA|RSA/ECB/PKCS1Padding)"', ln, re.IGNORECASE):
            _add_cand(found, 'RSA_PKCS1V15', idx, lines, 'java_jca')

        # JWT in Java (jjwt / auth0)
        if re.search(r'Jwt(?:s)?\.(?:parser|parserBuilder)\(\).*\.parseClaimsJwt\s*\(', ln):
            _add_cand(found, 'JWT_NO_VERIFY', idx, lines, 'java_jwt')

    # Prune spurious same-line / declaration-line artifacts cleanly (preserve HARDCODED_SECRET & HARDCODED_KEY)
    for (rid, ln) in list(found):
        line_low = cleaned[ln - 1].lower() if 1 <= ln <= len(cleaned) else ''
        if rid == 'AES_ECB' and 'rsa' in line_low and 'aes' not in line_low and 'sm4' not in line_low:
            del found[(rid, ln)]
        elif rid == 'WEAK_CIPHER' and ('DEPRECATED_CIPHER', ln) in found and re.search(r'\b(?:idea|rc4|rc2|blowfish|desede|tripledes|3des)\b', line_low):
            del found[(rid, ln)]
        elif rid == 'LOW_KDF_COST' and not re.search(r'new\s+PBEKeySpec|PBEParameterSpec|SecretKeyFactory', cleaned[ln - 1] if 1 <= ln <= len(cleaned) else ''):
            if re.search(r'^\s*(?:import|package|class|public|private|protected)\b', cleaned[ln - 1] if 1 <= ln <= len(cleaned) else ''):
                del found[(rid, ln)]


def _augment_other_lang_candidates(code, filename, lines, found, lang, external_consts=None):
    cleaned = _strip_c_comments_lines(code)
    ext_map = external_consts or {}
    local_consts = {}
    local_const_lines = {}
    key_name_re = re.compile(r'(?:^|_)(?:aes_?key|hmac_?key|signing_?key|vault_?key|master_?key|treasury_?key|enc_?key|cipher_?key|jwt_?key|secret_?key|key_?bytes)(?:$|_)', re.IGNORECASE)

    for idx, ln in enumerate(cleaned, 1):
        m = re.match(r'^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_]\w*)\s*(?::\s*[^=]+)?=\s*(.+?);?\s*$', ln)
        if m:
            vname, rhs = m.group(1), m.group(2).strip()
            iv = _parse_int_token(rhs, local_consts)
            if iv is not None:
                local_consts[vname] = iv
            elif re.search(r'["\'`]|Buffer\.(?:from|alloc)|\[\]byte', rhs):
                local_consts[vname] = rhs
                local_const_lines[vname] = idx
                if re.search(r'Buffer\.from\(\s*[\'"][^\'"]{8,}[\'"]|\[\]byte\(\s*["`][^"`]{8,}["`]\s*\)|^[\'"`][^\'"`]{12,}[\'"`]$', rhs) and (key_name_re.search(vname) or 'key' in vname.lower()):
                    _add_cand(found, 'HARDCODED_KEY', idx, lines, f'{lang}_const')

    def ext_lookup(expr):
        e = expr.strip()
        return ext_map.get(e) or ext_map.get(e.split('.')[-1] if '.' in e else e)

    for idx, ln in enumerate(cleaned, 1):
        s = ln.strip()
        if not s:
            continue
        if lang == 'go':
            if re.match(r'^(?:package|import)\b', s) or re.match(r'^["`]', s):
                continue
            if re.search(r'\b(?:md5|sha1)\.(?:New|Sum)\s*\(', s):
                _add_cand(found, 'WEAK_HASH', idx, lines, 'go_ast')
            if re.search(r'\b(?:des\.New(?:TripleDES)?Cipher|rc4\.NewCipher)\s*\(', s):
                _add_cand(found, 'DEPRECATED_CIPHER', idx, lines, 'go_ast')
            if re.search(r'\brsa\.(?:Encrypt|Decrypt|Sign|Verify)PKCS1v15\s*\(', s):
                _add_cand(found, 'RSA_PKCS1V15', idx, lines, 'go_ast')
            if re.search(r'\brsa\.GenerateKey\s*\([^,]+,\s*(?:512|768|1024)\s*\)', s):
                _add_cand(found, 'SHORT_RSA', idx, lines, 'go_ast')
            if re.search(r'InsecureSkipVerify\s*:\s*true\b', s):
                _add_cand(found, 'TLS_VERIFY_DISABLED', idx, lines, 'go_ast')
            if re.search(r'\btls\.Version(?:SSL30|TLS10|TLS11)\b', s):
                _add_cand(found, 'OBSOLETE_TLS', idx, lines, 'go_ast')
            if re.search(r'\brand\.(?:Int|Intn|Read|Float\d+|NewSource|Seed)\b', s) and 'crypto/rand' not in s:
                _add_cand(found, 'NONCRYPTO_RANDOM', idx, lines, 'go_ast')
            if re.search(r'\bsm4\.Sm4Ecb\b|\bSm4Ecb\b', s):
                _add_cand(found, 'AES_ECB', idx, lines, 'go_ast', detail='SM4 ECB mode lacks semantic security')
            if re.search(r'\bParseUnverified\s*\(|SigningMethodNone\b', s):
                _add_cand(found, 'JWT_NONE_ALG' if 'SigningMethodNone' in s else 'JWT_NO_VERIFY', idx, lines, 'go_ast')
            m_kdf = re.search(r'\bpbkdf2\.Key\s*\([^,]+,[^,]+,\s*([^,]+)', s)
            if m_kdf:
                iv = _parse_int_token(m_kdf.group(1), local_consts)
                ei = None if iv is not None else ext_lookup(m_kdf.group(1))
                if ei and isinstance(ei.get('value'), int):
                    iv = ei['value']
                if isinstance(iv, int) and iv < 100000:
                    det = (f"Cross-file constant '{ei['name']}'={iv} (< 100000) defined at {ei['file']}:{ei['line']}: {ei['evidence']}"
                           if ei else f'pbkdf2.Key iterations={iv} < 100000')
                    _add_cand(found, 'LOW_KDF_COST', idx, lines, 'cross_file_const' if ei else 'go_ast', detail=det)
            m_cip = re.search(r'\b(?:aes\.NewCipher|hmac\.New)\s*\((?:[^,]+,\s*)?([A-Za-z_][\w.]*|\[\]byte\([^)]+\))', s)
            if m_cip:
                arg = m_cip.group(1).strip()
                inner_m = re.match(r'^\[\]byte\(([^)]+)\)$', arg)
                lookup_name = inner_m.group(1).strip() if inner_m else arg
                ei = ext_lookup(lookup_name)
                if ei:
                    _add_cand(found, 'HARDCODED_KEY', idx, lines, 'cross_file_const',
                              detail=f"Cross-file constant '{ei['name']}' defined at {ei['file']}:{ei['line']}: {ei['evidence']}")
            m_iv = re.search(r'\b(?:cipher\.NewCBCEncrypter|cipher\.NewCFBEncrypter|\w+\.Seal)\s*\([^,]+,\s*([A-Za-z_][\w.]*|\[\]byte\([^)]+\))', s)
            if m_iv:
                arg = m_iv.group(1).strip()
                ei = ext_lookup(arg)
                if ei or '[]byte(' in arg:
                    det = (f"Cross-file constant '{ei['name']}' defined at {ei['file']}:{ei['line']}"
                           if ei else f'Static IV/nonce {arg}')
                    _add_cand(found, 'STATIC_IV_NONCE', idx, lines, 'cross_file_const' if ei else 'go_ast', detail=det)

        elif lang in ('js', 'ts'):
            if re.search(r'\bcreateCipher\s*\(', s):
                _add_cand(found, 'DEPRECATED_CIPHER', idx, lines, 'js_ast')
            if re.search(r'\bcreateCipheriv\s*\(\s*[\'"][^\'"]*-ecb[\'"]', s, re.IGNORECASE) or 'CryptoJS.mode.ECB' in s or re.search(r'\bsm4[_.-]?ecb\b', s, re.IGNORECASE):
                _add_cand(found, 'AES_ECB', idx, lines, 'js_ast')
            if re.search(r'\bcreateCipheriv\s*\(\s*[\'"](?:des|rc4|rc2|bf-)[^\'"]*[\'"]', s, re.IGNORECASE) or re.search(r'CryptoJS\.(?:DES|TripleDES|RC4)\b', s):
                _add_cand(found, 'DEPRECATED_CIPHER', idx, lines, 'js_ast')
            if re.search(r'\bcreateHash\s*\(\s*[\'"](?:md5|sha1)[\'"]', s, re.IGNORECASE) or re.search(r'CryptoJS\.(?:MD5|SHA1)\b', s):
                _add_cand(found, 'WEAK_HASH', idx, lines, 'js_ast')
            if 'Math.random(' in s:
                _add_cand(found, 'NONCRYPTO_RANDOM', idx, lines, 'js_ast')
            if re.search(r'rejectUnauthorized\s*:\s*false|NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*[\'"]0[\'"]', s):
                _add_cand(found, 'TLS_VERIFY_DISABLED', idx, lines, 'js_ast')
            if re.search(r'(?:SSLv3|TLSv1(?:_1)?)_method|minVersion\s*:\s*[\'"]TLSv1(?:\.1)?[\'"]', s):
                _add_cand(found, 'OBSOLETE_TLS', idx, lines, 'js_ast')
            if 'RSA_NO_PADDING' in s:
                _add_cand(found, 'RSA_NO_PADDING', idx, lines, 'js_ast')
            elif 'RSA_PKCS1_PADDING' in s:
                _add_cand(found, 'RSA_PKCS1V15', idx, lines, 'js_ast')
            if re.search(r'modulusLength\s*:\s*(?:512|768|1024)\b', s):
                _add_cand(found, 'SHORT_RSA', idx, lines, 'js_ast')
            if re.search(r'(?:alg(?:orithms?)?)\s*:\s*(?:\[[^\]]*[\'"]none[\'"]|[\'"]none[\'"])', s, re.IGNORECASE):
                _add_cand(found, 'JWT_NONE_ALG', idx, lines, 'js_ast')
            elif re.search(r'\bjwt\.decode\s*\(', s):
                _add_cand(found, 'JWT_NO_VERIFY', idx, lines, 'js_ast')
            if re.search(r'\^\s*\w+\[.*%\s*\w+\.length\]|\^\s*key', s):
                _add_cand(found, 'WEAK_CIPHER', idx, lines, 'js_ast', detail='Custom repeating-key XOR cipher')
            m_pb = re.search(r'\bpbkdf2(?:Sync)?\s*\([^,]+,[^,]+,\s*([^,]+)', s)
            if m_pb:
                iv = _parse_int_token(m_pb.group(1), local_consts)
                ei = None if iv is not None else ext_lookup(m_pb.group(1))
                if ei and isinstance(ei.get('value'), int):
                    iv = ei['value']
                if isinstance(iv, int) and iv < 100000:
                    _add_cand(found, 'LOW_KDF_COST', idx, lines, 'js_ast', detail=f'pbkdf2 iterations={iv} < 100000')
            m_ci = re.search(r'\bcreateCipheriv\s*\([^,]+,\s*([^,]+),\s*([^)]+)\)', s)
            if m_ci:
                k_arg, iv_arg = m_ci.group(1).strip(), m_ci.group(2).strip()
                ei_k = ext_lookup(k_arg)
                if ei_k:
                    _add_cand(found, 'HARDCODED_KEY', idx, lines, 'cross_file_const',
                              detail=f"Cross-file constant '{ei_k['name']}' defined at {ei_k['file']}:{ei_k['line']}")
                ei_iv = ext_lookup(iv_arg)
                if ei_iv or 'Buffer.from(' in iv_arg or 'Buffer.alloc(' in iv_arg:
                    det = (f"Cross-file constant '{ei_iv['name']}' defined at {ei_iv['file']}:{ei_iv['line']}"
                           if ei_iv else f'Static IV {iv_arg}')
                    _add_cand(found, 'STATIC_IV_NONCE', idx, lines, 'cross_file_const' if ei_iv else 'js_ast', detail=det)

    for (rid, ln) in list(found):
        line_raw = cleaned[ln - 1] if 1 <= ln <= len(cleaned) else ''
        line_low = line_raw.lower()
        if rid == 'AES_ECB' and 'rsa' in line_low and 'aes' not in line_low and 'sm4' not in line_low:
            del found[(rid, ln)]
        elif rid == 'WEAK_CIPHER' and ('DEPRECATED_CIPHER', ln) in found and re.search(r'\b(?:NewTripleDESCipher|rc4|3des|desede|tripledes|blowfish)\b', line_raw, re.IGNORECASE):
            del found[(rid, ln)]
        elif rid == 'JWT_NONE_ALG' and ('JWT_NO_VERIFY', ln) in found and 'none' not in line_low:
            del found[(rid, ln)]
        elif rid == 'LOW_KDF_COST' and not re.search(r'\b(?:pbkdf2|scrypt|bcrypt)\b', line_low):
            del found[(rid, ln)]
        elif rid == 'LOW_KDF_COST' and re.match(r'^\s*(?:import|package|func\s+|function\s+|def\s+|export\s+function)', line_raw):
            del found[(rid, ln)]


def retrieve_candidates(code, filename, valid_rules, external_consts=None):
    if len(code.encode('utf-8')) > 65536:
        raise ValueError('Source exceeds 64 KiB single-file audit limit')
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f'Unsupported audit language extension: {ext}')
    lines = code.splitlines()
    if ext == '.py':
        raw = _retrieve_python(code, filename, valid_rules)
        found = {(c['rule_id'], c['line']): c for c in raw}
        _augment_python_ast_candidates(code, filename, lines, found, external_consts=external_consts)
        return sorted((v for v in found.values() if v['rule_id'] in valid_rules), key=lambda x: (x['line'], x['rule_id']))
    if ext == '.java':
        raw = _retrieve_java(code, filename, valid_rules)
        found = {(c['rule_id'], c['line']): c for c in raw}
        _augment_java_candidates(code, filename, lines, found, external_consts=external_consts)
        return sorted((v for v in found.values() if v['rule_id'] in valid_rules), key=lambda x: (x['line'], x['rule_id']))
    found = {}
    _apply_regex_cues(code, filename, lines, found, lang=ext.lstrip('.'))
    _augment_other_lang_candidates(code, filename, lines, found, lang=ext.lstrip('.'), external_consts=external_consts)
    return sorted((v for v in found.values() if v['rule_id'] in valid_rules), key=lambda x: (x['line'], x['rule_id']))


def slice_context(code, target_line, max_chars=9000, window=45):
    """Build a line-numbered context slice preserving headers/imports and target neighborhood."""
    lines = code.splitlines()
    if sum(len(l) + 6 for l in lines) <= max_chars:
        return '\n'.join(f'{i}: {l}' for i, l in enumerate(lines, 1))
    header_end = min(len(lines), 25)
    lo = max(1, target_line - window)
    hi = min(len(lines), target_line + window)
    chosen = sorted(set(range(1, header_end + 1)) | set(range(lo, hi + 1)))
    parts = []
    prev = 0
    for ln in chosen:
        if prev and ln > prev + 1:
            parts.append(f'... [omitted lines {prev + 1}-{ln - 1}] ...')
        parts.append(f'{ln}: {lines[ln - 1]}')
        prev = ln
    if prev < len(lines):
        parts.append(f'... [omitted lines {prev + 1}-{len(lines)}] ...')
    text = '\n'.join(parts)
    if len(text) > max_chars:
        # Reserve the full evidence line before spending the remaining budget on context.
        center = f'{target_line}: {lines[target_line - 1]}'
        if len(center) > max_chars:
            raise ValueError(f'Target line {target_line} exceeds the evidence context budget')
        selected = {target_line: center}
        remaining = max_chars - len(center)
        for distance in range(1, window + 1):
            for number in (target_line - distance, target_line + distance):
                if 1 <= number <= len(lines):
                    entry = f'{number}: {lines[number - 1]}'
                    if len(entry) + 1 <= remaining:
                        selected[number] = entry
                        remaining -= len(entry) + 1
        text = '\n'.join(selected[number] for number in sorted(selected))
    return text
