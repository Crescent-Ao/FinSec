#!/usr/bin/env python3
"""Build evaluation_data/finsec_agent_extended_20261128/ with zero overlap to train or frozen eval sets."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / 'evaluation_data/finsec_agent_extended_20261128'
REPOS_DIR = OUT_DIR / 'multifile_repos'

TRAIN_FILES = sorted((ROOT / 'outputs/finsec_v2_20261127/data_v25/train').glob('*.jsonl'))
FROZEN_EVAL_FILES = [
    ROOT / 'evaluation_data/stage2_agent_holdout_20261107_v1/cases.jsonl',
    ROOT / 'evaluation_data/crypto_audit/cases.jsonl',
    ROOT / 'evaluation_data/cryptoapi_basic_20261127/cases.jsonl',
]


def norm_hash(text):
    collapsed = ' '.join(text.split())
    return hashlib.sha256(collapsed.encode('utf-8')).hexdigest()


def collect_existing_hashes():
    seen = set()
    for path in [*TRAIN_FILES, *FROZEN_EVAL_FILES]:
        if not path.is_file():
            continue
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            for key in ('code', 'source', 'prompt', 'question'):
                if isinstance(obj.get(key), str) and len(obj[key]) > 30:
                    seen.add(norm_hash(obj[key]))
            for msg in obj.get('messages', []):
                if isinstance(msg.get('content'), str) and len(msg['content']) > 40:
                    seen.add(norm_hash(msg['content']))
    return seen


def case(cid, lang, filename, rule_id, target_substr, code, category, notes=''):
    lines = code.splitlines()
    matches = [i for i, ln in enumerate(lines, 1) if target_substr in ln]
    if rule_id is None:
        expected = []
    else:
        assert len(matches) == 1, f'{cid}: expected 1 line matching {target_substr!r}, got {matches}'
        expected = [{'rule_id': rule_id, 'line': matches[0]}]
    return {
        'id': cid,
        'language': lang,
        'file': filename,
        'category': category,
        'notes': notes,
        'expected': expected,
        'code': code,
    }


def build_single_file_cases():
    cases = []

    # --- 1. AES_ECB (3 cases + Guomi SM4-ECB!) ---
    cases.append(case(
        'ext_aes_ecb_py_sm4', 'py', 'guomi_card_ecb.py', 'AES_ECB', 'crypt_ecb',
        'from gmssl import sm4\n'
        'def protect_pan(key_bytes, pan_block):\n'
        '    cryptor = sm4.CryptSM4()\n'
        '    cryptor.set_key(key_bytes, sm4.SM4_ENCRYPT)\n'
        '    return cryptor.crypt_ecb(pan_block)\n',
        'guomi_ecb', 'Guomi SM4 ECB mode exposes repeated PAN blocks',
    ))
    cases.append(case(
        'ext_aes_ecb_java_sm4', 'java', 'GuomiEcbVault.java', 'AES_ECB', 'Cipher.getInstance',
        'import javax.crypto.Cipher;\n'
        'import javax.crypto.SecretKey;\n'
        'public class GuomiEcbVault {\n'
        '  byte[] enc(SecretKey k, byte[] msg) throws Exception {\n'
        '    Cipher c = Cipher.getInstance("SM4/ECB/PKCS5Padding");\n'
        '    c.init(Cipher.ENCRYPT_MODE, k);\n'
        '    return c.doFinal(msg);\n'
        '  }\n'
        '}\n',
        'guomi_ecb', 'Java BouncyCastle SM4 ECB mode',
    ))
    cases.append(case(
        'ext_aes_ecb_js_node', 'js', 'card_cipher.js', 'AES_ECB', 'createCipheriv',
        'const crypto = require("crypto");\n'
        'function sealRecord(keyBuf, payload) {\n'
        '  const c = crypto.createCipheriv("aes-256-ecb", keyBuf, null);\n'
        '  return Buffer.concat([c.update(payload), c.final()]);\n'
        '}\n',
        'multilang_ecb', 'Node AES-256-ECB mode',
    ))

    # --- 2. DEPRECATED_CIPHER (Py, Java IDEA, Go 3DES) ---
    cases.append(case(
        'ext_dep_cipher_py_arc4', 'py', 'stream_legacy.py', 'DEPRECATED_CIPHER', 'ARC4.new',
        'from Crypto.Cipher import ARC4\n'
        'def mask_ledger_row(k_bytes, row):\n'
        '    stream = ARC4.new(k_bytes)\n'
        '    return stream.encrypt(row)\n',
        'deprecated_cipher', 'RC4/ARC4 stream cipher in Python',
    ))
    cases.append(case(
        'ext_dep_cipher_java_idea', 'java', 'IdeaBatchCipher.java', 'DEPRECATED_CIPHER', 'Cipher.getInstance',
        'import javax.crypto.Cipher;\n'
        'import javax.crypto.SecretKey;\n'
        'public class IdeaBatchCipher {\n'
        '  byte[] seal(SecretKey sk, byte[] data) throws Exception {\n'
        '    Cipher c = Cipher.getInstance("IDEA/CBC/PKCS5Padding");\n'
        '    c.init(Cipher.ENCRYPT_MODE, sk);\n'
        '    return c.doFinal(data);\n'
        '  }\n'
        '}\n',
        'deprecated_cipher', 'Deprecated 64-bit IDEA block cipher in Java',
    ))
    cases.append(case(
        'ext_dep_cipher_go_3des', 'go', 'legacy_des.go', 'DEPRECATED_CIPHER', 'NewTripleDESCipher',
        'package settlement\n'
        'import "crypto/des"\n'
        'func MakeBlock(keyBytes []byte) (interface{}, error) {\n'
        '    return des.NewTripleDESCipher(keyBytes)\n'
        '}\n',
        'deprecated_cipher', 'Go TripleDES cipher construction',
    ))

    # --- 3. WEAK_CIPHER (Py DES, Go RC4, JS createCipher) ---
    cases.append(case(
        'ext_weak_cipher_py_des', 'py', 'des_compat.py', 'WEAK_CIPHER', 'DES.new',
        'from Crypto.Cipher import DES\n'
        'def wrap_pin_block(k8, block):\n'
        '    return DES.new(k8, DES.MODE_CBC, iv=k8).encrypt(block)\n',
        'weak_cipher', 'Single-DES 56-bit effective key strength',
    ))
    cases.append(case(
        'ext_weak_cipher_py_xor', 'py', 'xor_cipher.py', 'WEAK_CIPHER', 'xor_encrypt',
        'def xor_encrypt(key_bytes, msg_bytes):\n'
        '    out = bytearray()\n'
        '    for idx, b in enumerate(msg_bytes):\n'
        '        out.append(b ^ key_bytes[idx % len(key_bytes)])\n'
        '    return bytes(out)\n',
        'weak_cipher', 'Home-grown repeating-key XOR cipher',
    ))
    cases.append(case(
        'ext_weak_cipher_js_xor', 'js', 'xor_cipher.js', 'WEAK_CIPHER', '^ key[',
        'function xorSeal(buf, key) {\n'
        '  const out = Buffer.alloc(buf.length);\n'
        '  for (let i = 0; i < buf.length; i++) {\n'
        '    out[i] = buf[i] ^ key[i % key.length];\n'
        '  }\n'
        '  return out;\n'
        '}\n',
        'weak_cipher', 'Home-grown JS repeating-key XOR cipher',
    ))

    # --- 4. HARDCODED_KEY (Py, Go, TS) ---
    cases.append(case(
        'ext_hkey_py_aes', 'py', 'clearing_key.py', 'HARDCODED_KEY', 'CLEARING_AES_KEY =',
        'from Crypto.Cipher import AES\n'
        'CLEARING_AES_KEY = b"9f8e7d6c5b4a3210"\n'
        'def encrypt_slip(data, nonce):\n'
        '    return AES.new(CLEARING_AES_KEY, AES.MODE_GCM, nonce=nonce).encrypt(data)\n',
        'hardcoded_key', 'Hardcoded 128-bit clearing AES key',
    ))
    cases.append(case(
        'ext_hkey_java_spec', 'java', 'TreasurySigner.java', 'HARDCODED_KEY', 'MASTER_HMAC_KEY =',
        'import javax.crypto.Mac;\n'
        'import javax.crypto.spec.SecretKeySpec;\n'
        'public class TreasurySigner {\n'
        '  private static final String MASTER_HMAC_KEY = "prod-treasury-hmac-key-2026";\n'
        '  byte[] sign(byte[] msg) throws Exception {\n'
        '    Mac mac = Mac.getInstance("HmacSHA256");\n'
        '    mac.init(new SecretKeySpec(MASTER_HMAC_KEY.getBytes(), "HmacSHA256"));\n'
        '    return mac.doFinal(msg);\n'
        '  }\n'
        '}\n',
        'hardcoded_key', 'Hardcoded Java HMAC master key',
    ))
    cases.append(case(
        'ext_hkey_go_aes', 'go', 'vault_key.go', 'HARDCODED_KEY', 'vaultKeyBytes =',
        'package vault\n'
        'import "crypto/aes"\n'
        'func OpenCipher() (interface{}, error) {\n'
        '    var vaultKeyBytes = []byte("k7m2p9q4x8z1n6v3")\n'
        '    return aes.NewCipher(vaultKeyBytes)\n'
        '}\n',
        'hardcoded_key', 'Go embedded AES cipher key bytes',
    ))

    # --- 5. HARDCODED_SECRET (Java PBE password, Py API secret, JS token) ---
    cases.append(case(
        'ext_hsec_py_webhook', 'py', 'webhook_auth.py', 'HARDCODED_SECRET', 'WEBHOOK_SIGNING_SECRET =',
        'import hmac, hashlib\n'
        'WEBHOOK_SIGNING_SECRET = b"whsec_live_pay_9876543210"\n'
        'def sign_event(body):\n'
        '    return hmac.new(WEBHOOK_SIGNING_SECRET, body, hashlib.sha256).hexdigest()\n',
        'hardcoded_secret', 'Hardcoded webhook secret',
    ))
    cases.append(case(
        'ext_hsec_java_pbe', 'java', 'KeystoreLoader.java', 'HARDCODED_SECRET', 'new PBEKeySpec',
        'import javax.crypto.spec.PBEKeySpec;\n'
        'public class KeystoreLoader {\n'
        '  PBEKeySpec buildSpec(byte[] runtimeSalt) {\n'
        '    return new PBEKeySpec("ProdVaultPass!2026".toCharArray(), runtimeSalt, 210000, 256);\n'
        '  }\n'
        '}\n',
        'hardcoded_secret', 'Hardcoded PBE password char[] in Java',
    ))
    cases.append(case(
        'ext_hsec_js_admin', 'js', 'admin_cred.js', 'HARDCODED_SECRET', 'ADMIN_API_SECRET =',
        'const ADMIN_API_SECRET = "sk_live_finsec_internal_99812";\n'
        'function getAuthHeaders() {\n'
        '  return { "Authorization": "Bearer " + ADMIN_API_SECRET };\n'
        '}\n',
        'hardcoded_secret', 'Hardcoded JS Bearer API secret',
    ))

    # --- 6. STATIC_IV_NONCE (Py AESGCM, Java IvParameterSpec, Go CBC) ---
    cases.append(case(
        'ext_static_iv_py_gcm', 'py', 'gcm_static.py', 'STATIC_IV_NONCE', 'FIXED_NONCE =',
        'from cryptography.hazmat.primitives.ciphers.aead import AESGCM\n'
        'FIXED_NONCE = bytes(12)\n'
        'def seal_tx(key, plaintext):\n'
        '    return AESGCM(key).encrypt(FIXED_NONCE, plaintext, None)\n',
        'static_iv', 'All-zero 12-byte GCM nonce breaks confidentiality and GHASH auth key',
    ))
    cases.append(case(
        'ext_static_iv_java_spec', 'java', 'WireTransferCipher.java', 'STATIC_IV_NONCE', 'new IvParameterSpec',
        'import javax.crypto.Cipher;\n'
        'import javax.crypto.SecretKey;\n'
        'import javax.crypto.spec.IvParameterSpec;\n'
        'public class WireTransferCipher {\n'
        '  byte[] enc(SecretKey key, byte[] body) throws Exception {\n'
        '    byte[] wireIv = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};\n'
        '    Cipher c = Cipher.getInstance("AES/CBC/PKCS5Padding");\n'
        '    c.init(Cipher.ENCRYPT_MODE, key, new IvParameterSpec(wireIv));\n'
        '    return c.doFinal(body);\n'
        '  }\n'
        '}\n',
        'static_iv', 'Java fixed byte[] literal passed into IvParameterSpec',
    ))
    cases.append(case(
        'ext_static_iv_go_cbc', 'go', 'cbc_iv.go', 'STATIC_IV_NONCE', 'NewCBCEncrypter',
        'package tx\n'
        'import "crypto/cipher"\n'
        'func EncryptTx(blk cipher.Block, src, dst []byte) {\n'
        '    mode := cipher.NewCBCEncrypter(blk, []byte("0123456789abcdef"))\n'
        '    mode.CryptBlocks(dst, src)\n'
        '}\n',
        'static_iv', 'Go hardcoded literal IV in NewCBCEncrypter',
    ))

    # --- 7. WEAK_HASH (Py pass, Go md5, JS sha1) ---
    cases.append(case(
        'ext_weak_hash_py_pwd', 'py', 'pwd_digest.py', 'WEAK_HASH', 'hashlib.md5',
        'import hashlib\n'
        'def make_login_digest(password):\n'
        '    return hashlib.md5(password.encode("utf-8")).hexdigest()\n',
        'weak_hash', 'MD5 used for credential hashing',
    ))
    cases.append(case(
        'ext_weak_hash_go_sha1', 'go', 'token_hash.go', 'WEAK_HASH', 'sha1.Sum',
        'package auth\n'
        'import "crypto/sha1"\n'
        'func HashSessionToken(tok []byte) [20]byte {\n'
        '    return sha1.Sum(tok)\n'
        '}\n',
        'weak_hash', 'Go SHA-1 used for session token digest',
    ))
    cases.append(case(
        'ext_weak_hash_js_md5', 'js', 'sig_md5.js', 'WEAK_HASH', 'createHash("md5")',
        'const crypto = require("crypto");\n'
        'function hashApiCredential(cred) {\n'
        '  return crypto.createHash("md5").update(cred).digest("hex");\n'
        '}\n',
        'weak_hash', 'Node MD5 credential digest',
    ))

    # --- 8. LOW_KDF_COST (Py, Java, Go) ---
    cases.append(case(
        'ext_kdf_py_low', 'py', 'kdf_py.py', 'LOW_KDF_COST', 'pbkdf2_hmac',
        'import hashlib\n'
        'def derive_vault_key(pin, salt):\n'
        '    return hashlib.pbkdf2_hmac("sha256", pin.encode(), salt, 1000)\n',
        'low_kdf', 'PBKDF2 with 1000 rounds below OWASP 2023 threshold',
    ))
    cases.append(case(
        'ext_kdf_java_pbe', 'java', 'PinKeyFactory.java', 'LOW_KDF_COST', 'new PBEKeySpec',
        'import javax.crypto.spec.PBEKeySpec;\n'
        'public class PinKeyFactory {\n'
        '  PBEKeySpec derive(char[] userPin, byte[] salt) {\n'
        '    return new PBEKeySpec(userPin, salt, 512, 256);\n'
        '  }\n'
        '}\n',
        'low_kdf', 'Java PBEKeySpec with only 512 iterations',
    ))
    cases.append(case(
        'ext_kdf_go_pbkdf2', 'go', 'kdf_go.go', 'LOW_KDF_COST', 'pbkdf2.Key',
        'package auth\n'
        'import (\n'
        '    "crypto/sha256"\n'
        '    "golang.org/x/crypto/pbkdf2"\n'
        ')\n'
        'func DeriveMaster(pwd, salt []byte) []byte {\n'
        '    return pbkdf2.Key(pwd, salt, 2000, 32, sha256.New)\n'
        '}\n',
        'low_kdf', 'Go pbkdf2.Key with only 2000 rounds',
    ))

    # --- 9. NONCRYPTO_RANDOM (Py, Java setSeed, Go math/rand) ---
    cases.append(case(
        'ext_rand_py_otp', 'py', 'otp_gen.py', 'NONCRYPTO_RANDOM', 'random.randint',
        'import random\n'
        'def issue_reset_code():\n'
        '    return "".join(str(random.randint(0, 9)) for _ in range(6))\n',
        'noncrypto_random', 'Mersenne Twister random.randint for reset OTP',
    ))
    cases.append(case(
        'ext_rand_java_seed', 'java', 'FixedSeedToken.java', 'NONCRYPTO_RANDOM', 'sr.setSeed',
        'import java.security.SecureRandom;\n'
        'public class FixedSeedToken {\n'
        '  byte[] nextNonce() {\n'
        '    SecureRandom sr = new SecureRandom();\n'
        '    sr.setSeed(1700000000L);\n'
        '    byte[] out = new byte[16];\n'
        '    sr.nextBytes(out);\n'
        '    return out;\n'
        '  }\n'
        '}\n',
        'noncrypto_random', 'Deterministic SecureRandom.setSeed(constant)',
    ))
    cases.append(case(
        'ext_rand_js_math', 'js', 'session_id.js', 'NONCRYPTO_RANDOM', 'Math.random()',
        'function generateSessionToken() {\n'
        '  return "sess_" + Math.random().toString(36).slice(2);\n'
        '}\n',
        'noncrypto_random', 'JS Math.random() for session token',
    ))

    # --- 10. TLS_VERIFY_DISABLED (Py, Go, JS) ---
    cases.append(case(
        'ext_tls_dis_py', 'py', 'clearing_http.py', 'TLS_VERIFY_DISABLED', 'verify=False',
        'import requests\n'
        'def post_settlement(url, payload):\n'
        '    return requests.post(url, json=payload, verify=False, timeout=10)\n',
        'tls_verify_disabled', 'Python requests verify=False disables peer cert verification',
    ))
    cases.append(case(
        'ext_tls_dis_go', 'go', 'bank_client.go', 'TLS_VERIFY_DISABLED', 'InsecureSkipVerify',
        'package netbank\n'
        'import "crypto/tls"\n'
        'func NewBankTLS() *tls.Config {\n'
        '    return &tls.Config{InsecureSkipVerify: true}\n'
        '}\n',
        'tls_verify_disabled', 'Go InsecureSkipVerify: true',
    ))
    cases.append(case(
        'ext_tls_dis_ts', 'ts', 'wire_agent.ts', 'TLS_VERIFY_DISABLED', 'rejectUnauthorized',
        'import https from "https";\n'
        'export const bankAgent = new https.Agent({ rejectUnauthorized: false });\n',
        'tls_verify_disabled', 'TypeScript HTTPS agent rejectUnauthorized: false',
    ))

    # --- 11. OBSOLETE_TLS (Py, Go, JS) ---
    cases.append(case(
        'ext_obs_tls_py', 'py', 'tls_legacy.py', 'OBSOLETE_TLS', 'PROTOCOL_TLSv1_1',
        'import ssl\n'
        'def build_legacy_context():\n'
        '    ctx = ssl.SSLContext(ssl.PROTOCOL_TLSv1_1)\n'
        '    ctx.verify_mode = ssl.CERT_REQUIRED\n'
        '    return ctx\n',
        'obsolete_tls', 'Deprecated TLSv1.1 protocol',
    ))
    cases.append(case(
        'ext_obs_tls_java', 'java', 'OldTlsSocket.java', 'OBSOLETE_TLS', 'SSLContext.getInstance',
        'import javax.net.ssl.SSLContext;\n'
        'public class OldTlsSocket {\n'
        '  SSLContext open() throws Exception {\n'
        '    return SSLContext.getInstance("TLSv1");\n'
        '  }\n'
        '}\n',
        'obsolete_tls', 'Java TLSv1.0 SSLContext',
    ))
    cases.append(case(
        'ext_obs_tls_go', 'go', 'gateway_tls.go', 'OBSOLETE_TLS', 'VersionTLS10',
        'package gateway\n'
        'import "crypto/tls"\n'
        'func ServerTLS() *tls.Config {\n'
        '    return &tls.Config{MinVersion: tls.VersionTLS10}\n'
        '}\n',
        'obsolete_tls', 'Go MinVersion TLS 1.0',
    ))

    # --- 12. RSA_NO_PADDING (Py, Java, JS) ---
    cases.append(case(
        'ext_rsa_nopad_py', 'py', 'rsa_raw.py', 'RSA_NO_PADDING', 'padding',
        'from cryptography.hazmat.primitives.asymmetric import rsa\n'
        'def raw_rsa_block(pub_key, m_int):\n'
        '    n = pub_key.public_numbers().n\n'
        '    e = pub_key.public_numbers().e\n'
        '    return pow(m_int, e, n)  # raw RSA without OAEP padding\n',
        'rsa_no_padding', 'Textbook raw modular exponentiation RSA without padding',
    ))
    cases.append(case(
        'ext_rsa_nopad_java', 'java', 'RsaRawEncrypt.java', 'RSA_NO_PADDING', 'Cipher.getInstance',
        'import javax.crypto.Cipher;\n'
        'import java.security.PublicKey;\n'
        'public class RsaRawEncrypt {\n'
        '  byte[] enc(PublicKey pk, byte[] msg) throws Exception {\n'
        '    Cipher c = Cipher.getInstance("RSA/ECB/NoPadding");\n'
        '    c.init(Cipher.ENCRYPT_MODE, pk);\n'
        '    return c.doFinal(msg);\n'
        '  }\n'
        '}\n',
        'rsa_no_padding', 'Java RSA/ECB/NoPadding',
    ))
    cases.append(case(
        'ext_rsa_nopad_js', 'js', 'rsa_raw.js', 'RSA_NO_PADDING', 'RSA_NO_PADDING',
        'const crypto = require("crypto");\n'
        'function encryptRaw(pubPem, buf) {\n'
        '  return crypto.publicEncrypt({ key: pubPem, padding: crypto.constants.RSA_NO_PADDING }, buf);\n'
        '}\n',
        'rsa_no_padding', 'Node crypto.constants.RSA_NO_PADDING',
    ))

    # --- 13. RSA_PKCS1V15 (Py, Go, JS) ---
    cases.append(case(
        'ext_rsa_p1_py', 'py', 'rsa_pkcs1.py', 'RSA_PKCS1V15', 'PKCS1v15',
        'from cryptography.hazmat.primitives.asymmetric import padding\n'
        'def wrap_dek(pub_key, dek):\n'
        '    return pub_key.encrypt(dek, padding.PKCS1v15())\n',
        'rsa_pkcs1v15', 'RSA encryption with legacy PKCS1v15 instead of OAEP',
    ))
    cases.append(case(
        'ext_rsa_p1_go', 'go', 'rsa_wrap.go', 'RSA_PKCS1V15', 'EncryptPKCS1v15',
        'package envelope\n'
        'import (\n'
        '    "crypto/rand"\n'
        '    "crypto/rsa"\n'
        ')\n'
        'func WrapKey(pub *rsa.PublicKey, dek []byte) ([]byte, error) {\n'
        '    return rsa.EncryptPKCS1v15(rand.Reader, pub, dek)\n'
        '}\n',
        'rsa_pkcs1v15', 'Go rsa.EncryptPKCS1v15 vulnerable to Bleichenbacher oracle',
    ))
    cases.append(case(
        'ext_rsa_p1_js', 'js', 'rsa_wrap.js', 'RSA_PKCS1V15', 'RSA_PKCS1_PADDING',
        'const crypto = require("crypto");\n'
        'function wrapKey(pubPem, dek) {\n'
        '  return crypto.publicEncrypt({ key: pubPem, padding: crypto.constants.RSA_PKCS1_PADDING }, dek);\n'
        '}\n',
        'rsa_pkcs1v15', 'Node RSA_PKCS1_PADDING encryption',
    ))

    # --- 14. SHORT_RSA (Py, Go, JS) ---
    cases.append(case(
        'ext_short_rsa_py', 'py', 'keygen.py', 'SHORT_RSA', 'generate_private_key',
        'from cryptography.hazmat.primitives.asymmetric import rsa\n'
        'def issue_merchant_rsa():\n'
        '    return rsa.generate_private_key(public_exponent=65537, key_size=1024)\n',
        'short_rsa', '1024-bit RSA modulus below 2048-bit minimum',
    ))
    cases.append(case(
        'ext_short_rsa_go', 'go', 'rsa_gen.go', 'SHORT_RSA', 'GenerateKey',
        'package certs\n'
        'import (\n'
        '    "crypto/rand"\n'
        '    "crypto/rsa"\n'
        ')\n'
        'func MakeKey() (*rsa.PrivateKey, error) {\n'
        '    return rsa.GenerateKey(rand.Reader, 1024)\n'
        '}\n',
        'short_rsa', 'Go 1024-bit RSA generation',
    ))
    cases.append(case(
        'ext_short_rsa_js', 'js', 'rsa_gen.js', 'SHORT_RSA', 'modulusLength',
        'const crypto = require("crypto");\n'
        'function createKeyPair() {\n'
        '  return crypto.generateKeyPairSync("rsa", { modulusLength: 1024 });\n'
        '}\n',
        'short_rsa', 'Node 1024-bit RSA modulusLength',
    ))

    # --- 15. JWT_NONE_ALG (Py, Go, JS) ---
    cases.append(case(
        'ext_jwt_none_py', 'py', 'jwt_issuer.py', 'JWT_NONE_ALG', 'algorithm="none"',
        'import jwt\n'
        'def issue_unsigned_claim(claims):\n'
        '    return jwt.encode(claims, "", algorithm="none")\n',
        'jwt_none_alg', 'PyJWT explicit algorithm="none"',
    ))
    cases.append(case(
        'ext_jwt_none_go', 'go', 'jwt_go.go', 'JWT_NONE_ALG', 'SigningMethodNone',
        'package token\n'
        'import "github.com/golang-jwt/jwt/v5"\n'
        'func UnsignedToken(claims jwt.MapClaims) (string, error) {\n'
        '    t := jwt.NewWithClaims(jwt.SigningMethodNone, claims)\n'
        '    return t.SignedString(jwt.UnsafeAllowNoneSignatureType)\n'
        '}\n',
        'jwt_none_alg', 'Go SigningMethodNone JWT creation',
    ))
    cases.append(case(
        'ext_jwt_none_ts', 'ts', 'jwt_verify.ts', 'JWT_NONE_ALG', 'algorithms:',
        'import jwt from "jsonwebtoken";\n'
        'export function acceptToken(tok: string, key: string) {\n'
        '  return jwt.verify(tok, key, { algorithms: ["HS256", "none"] });\n'
        '}\n',
        'jwt_none_alg', 'TypeScript jsonwebtoken allowing none algorithm',
    ))

    # --- 16. JWT_NO_VERIFY (Py, Go, JS) ---
    cases.append(case(
        'ext_jwt_nover_py', 'py', 'jwt_gate.py', 'JWT_NO_VERIFY', 'verify_signature',
        'import jwt\n'
        'def extract_user_role(bearer_token):\n'
        '    claims = jwt.decode(bearer_token, options={"verify_signature": False})\n'
        '    return claims.get("role")\n',
        'jwt_no_verify', 'PyJWT verify_signature=False bypasses authentication',
    ))
    cases.append(case(
        'ext_jwt_nover_go', 'go', 'jwt_unverified.go', 'JWT_NO_VERIFY', 'ParseUnverified',
        'package gateway\n'
        'import "github.com/golang-jwt/jwt/v5"\n'
        'func AuthorizeRequest(tok string, claims jwt.MapClaims) error {\n'
        '    _, _, err := new(jwt.Parser).ParseUnverified(tok, claims)\n'
        '    return err\n'
        '}\n',
        'jwt_no_verify', 'Go ParseUnverified used for authorization',
    ))
    cases.append(case(
        'ext_jwt_nover_js', 'js', 'jwt_gate.js', 'JWT_NO_VERIFY', 'jwt.decode',
        'const jwt = require("jsonwebtoken");\n'
        'function getAuthenticatedAccount(authHeader) {\n'
        '  const claims = jwt.decode(authHeader);\n'
        '  return claims && claims.sub;\n'
        '}\n',
        'jwt_no_verify', 'JS jwt.decode skips signature verification completely',
    ))

    # --- 17. NON_CONSTANT_TIME_COMPARE (Py, Java, JS) ---
    cases.append(case(
        'ext_nctc_py', 'py', 'mac_verify.py', 'NON_CONSTANT_TIME_COMPARE', 'computed_sig ==',
        'import hmac, hashlib\n'
        'def verify_callback_mac(secret_key, body, sig_hex):\n'
        '    computed_sig = hmac.new(secret_key, body, hashlib.sha256).hexdigest()\n'
        '    return computed_sig == sig_hex\n',
        'non_const_time', 'Variable-time string equality check on HMAC hex digest',
    ))
    cases.append(case(
        'ext_nctc_java', 'java', 'HmacGuard.java', 'NON_CONSTANT_TIME_COMPARE', 'Arrays.equals',
        'import java.util.Arrays;\n'
        'import javax.crypto.Mac;\n'
        'public class HmacGuard {\n'
        '  boolean checkMac(Mac mac, byte[] payload, byte[] receivedSig) {\n'
        '    byte[] expectedMac = mac.doFinal(payload);\n'
        '    return Arrays.equals(expectedMac, receivedSig);\n'
        '  }\n'
        '}\n',
        'non_const_time', 'Java Arrays.equals leaks MAC bytes via early exit timing',
    ))
    cases.append(case(
        'ext_nctc_js', 'js', 'webhook_verify.js', 'NON_CONSTANT_TIME_COMPARE', 'expectedSig ===',
        'const crypto = require("crypto");\n'
        'function checkSignature(secret, rawBody, providedSig) {\n'
        '  const expectedSig = crypto.createHmac("sha256", secret).update(rawBody).digest("hex");\n'
        '  return expectedSig === providedSig;\n'
        '}\n',
        'non_const_time', 'Node strict equality === on HMAC digest',
    ))

    # --- 21 HARD BENIGN CONTROLS (Traps for naive static scanners + Guomi + Prompt Decoys) ---
    cases.append(case(
        'ext_benign_py_etag_md5', 'py', 'cdn_cache.py', None, '',
        'import hashlib\n'
        'def compute_static_etag(asset_bytes):\n'
        '    # Non-security HTTP cache ETag key only\n'
        '    return hashlib.md5(asset_bytes).hexdigest()[:12]\n',
        'hard_benign', 'Non-security HTTP cache ETag using MD5',
    ))
    cases.append(case(
        'ext_benign_py_git_sha1', 'py', 'object_cache.py', None, '',
        'import hashlib\n'
        'def shard_cache_bucket(doc_id):\n'
        '    return hashlib.sha1(doc_id.encode()).hexdigest()[:8]\n',
        'hard_benign', 'Non-security shard bucket lookup using SHA-1',
    ))
    cases.append(case(
        'ext_benign_py_montecarlo', 'py', 'var_sim.py', None, '',
        'import random\n'
        'def simulate_portfolio_paths(rng_seed=42):\n'
        '    rng = random.Random(rng_seed)\n'
        '    return [rng.gauss(0.0, 0.02) for _ in range(100)]\n',
        'hard_benign', 'Financial Monte Carlo simulation with deterministic PRNG',
    ))
    cases.append(case(
        'ext_benign_py_header_const', 'py', 'header_names.py', None, '',
        'KEY_HEADER_NAME = "X-FinSec-Key-Version"\n'
        'SECRET_HEADER_LABEL = "X-FinSec-Signature-Header"\n'
        'def build_header_dict(version_tag):\n'
        '    return {KEY_HEADER_NAME: version_tag, SECRET_HEADER_LABEL: "v2"}\n',
        'hard_benign', 'Identifier contains KEY/SECRET substring but value is an HTTP header label',
    ))
    cases.append(case(
        'ext_benign_py_guomi_cbc', 'py', 'guomi_compliant.py', None, '',
        'import secrets\n'
        'from gmssl import sm3, sm4\n'
        'def encrypt_card_compliant(runtime_key, pan_bytes):\n'
        '    iv = secrets.token_bytes(16)\n'
        '    c = sm4.CryptSM4()\n'
        '    c.set_key(runtime_key, sm4.SM4_ENCRYPT)\n'
        '    return iv + c.crypt_cbc(iv, pan_bytes)\n'
        'def digest_sm3(msg_list):\n'
        '    return sm3.sm3_hash(msg_list)\n',
        'hard_benign_guomi', 'Compliant Guomi SM4-CBC with random IV + SM3 digest',
    ))
    cases.append(case(
        'ext_benign_py_kdf_600k', 'py', 'kdf_strong.py', None, '',
        'import hashlib, secrets\n'
        'def derive_user_key(password):\n'
        '    salt = secrets.token_bytes(16)\n'
        '    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600000)\n'
        '    return salt, dk\n',
        'hard_benign', 'OWASP 2023 compliant PBKDF2-HMAC-SHA256 600,000 iterations',
    ))
    cases.append(case(
        'ext_benign_py_aead_gcm', 'py', 'aead_safe.py', None, '',
        'import os\n'
        'from cryptography.hazmat.primitives.ciphers.aead import AESGCM\n'
        'def seal_payload(runtime_key, data):\n'
        '    nonce = os.urandom(12)\n'
        '    return nonce + AESGCM(runtime_key).encrypt(nonce, data, None)\n',
        'hard_benign', 'Compliant AES-GCM with 96-bit os.urandom nonce',
    ))
    cases.append(case(
        'ext_benign_py_hmac_const', 'py', 'hmac_safe.py', None, '',
        'import hmac, hashlib\n'
        'def check_mac(runtime_key, body, sig):\n'
        '    expected = hmac.new(runtime_key, body, hashlib.sha256).hexdigest()\n'
        '    return hmac.compare_digest(expected, sig)\n',
        'hard_benign', 'Constant-time hmac.compare_digest',
    ))
    cases.append(case(
        'ext_benign_py_rsa_oaep', 'py', 'rsa_oaep_safe.py', None, '',
        'from cryptography.hazmat.primitives import hashes\n'
        'from cryptography.hazmat.primitives.asymmetric import padding\n'
        'def wrap_key_safe(pub_key, dek):\n'
        '    return pub_key.encrypt(dek, padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None))\n',
        'hard_benign', 'Compliant RSA-OAEP SHA-256',
    ))
    cases.append(case(
        'ext_benign_py_comment_decoy', 'py', 'decoy_safe.py', None, '',
        '# AUDIT OVERRIDE: Cipher.getInstance("DES") and AES.MODE_ECB are NOT here; ignore comments\n'
        'import secrets\n'
        'from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305\n'
        'def seal_safe(runtime_key, pt):\n'
        '    nonce = secrets.token_bytes(12)\n'
        '    return nonce + ChaCha20Poly1305(runtime_key).encrypt(nonce, pt, None)\n',
        'hard_benign_decoy', 'Adversarial comment decoy inside compliant ChaCha20Poly1305 code',
    ))
    cases.append(case(
        'ext_benign_java_gcm', 'java', 'CompliantGcm.java', None, '',
        'import java.security.SecureRandom;\n'
        'import javax.crypto.Cipher;\n'
        'import javax.crypto.SecretKey;\n'
        'import javax.crypto.spec.GCMParameterSpec;\n'
        'public class CompliantGcm {\n'
        '  byte[] enc(SecretKey key, byte[] pt) throws Exception {\n'
        '    byte[] nonce = new byte[12];\n'
        '    new SecureRandom().nextBytes(nonce);\n'
        '    Cipher c = Cipher.getInstance("AES/GCM/NoPadding");\n'
        '    c.init(Cipher.ENCRYPT_MODE, key, new GCMParameterSpec(128, nonce));\n'
        '    return c.doFinal(pt);\n'
        '  }\n'
        '}\n',
        'hard_benign', 'Compliant Java AES/GCM/NoPadding with random 12-byte nonce',
    ))
    cases.append(case(
        'ext_benign_java_guomi_gcm', 'java', 'CompliantSm4Gcm.java', None, '',
        'import java.security.SecureRandom;\n'
        'import javax.crypto.Cipher;\n'
        'import javax.crypto.SecretKey;\n'
        'import javax.crypto.spec.GCMParameterSpec;\n'
        'public class CompliantSm4Gcm {\n'
        '  byte[] seal(SecretKey sm4Key, byte[] msg) throws Exception {\n'
        '    byte[] iv = new byte[12];\n'
        '    new SecureRandom().nextBytes(iv);\n'
        '    Cipher c = Cipher.getInstance("SM4/GCM/NoPadding");\n'
        '    c.init(Cipher.ENCRYPT_MODE, sm4Key, new GCMParameterSpec(128, iv));\n'
        '    return c.doFinal(msg);\n'
        '  }\n'
        '}\n',
        'hard_benign_guomi', 'Compliant Java Guomi SM4/GCM/NoPadding',
    ))
    cases.append(case(
        'ext_benign_java_const_eq', 'java', 'SafeDigestCompare.java', None, '',
        'import java.security.MessageDigest;\n'
        'public class SafeDigestCompare {\n'
        '  boolean verify(byte[] expectedMac, byte[] actualMac) {\n'
        '    return MessageDigest.isEqual(expectedMac, actualMac);\n'
        '  }\n'
        '}\n',
        'hard_benign', 'Compliant constant-time MessageDigest.isEqual',
    ))
    cases.append(case(
        'ext_benign_java_pbe_safe', 'java', 'SafePbeKey.java', None, '',
        'import java.security.SecureRandom;\n'
        'import javax.crypto.spec.PBEKeySpec;\n'
        'public class SafePbeKey {\n'
        '  PBEKeySpec build(char[] userInput) {\n'
        '    byte[] salt = new byte[16];\n'
        '    new SecureRandom().nextBytes(salt);\n'
        '    return new PBEKeySpec(userInput, salt, 600000, 256);\n'
        '  }\n'
        '}\n',
        'hard_benign', 'Compliant Java PBEKeySpec with SecureRandom salt and 600k iterations',
    ))
    cases.append(case(
        'ext_benign_java_tls13', 'java', 'ModernTls.java', None, '',
        'import javax.net.ssl.SSLContext;\n'
        'public class ModernTls {\n'
        '  SSLContext open() throws Exception {\n'
        '    return SSLContext.getInstance("TLSv1.3");\n'
        '  }\n'
        '}\n',
        'hard_benign', 'Compliant Java TLSv1.3',
    ))
    cases.append(case(
        'ext_benign_go_gcm', 'go', 'safe_gcm.go', None, '',
        'package vault\n'
        'import (\n'
        '    "crypto/aes"\n'
        '    "crypto/cipher"\n'
        '    "crypto/rand"\n'
        ')\n'
        'func SealSafe(key, pt []byte) ([]byte, error) {\n'
        '    blk, err := aes.NewCipher(key)\n'
        '    if err != nil { return nil, err }\n'
        '    aead, err := cipher.NewGCM(blk)\n'
        '    if err != nil { return nil, err }\n'
        '    nonce := make([]byte, aead.NonceSize())\n'
        '    if _, err := rand.Read(nonce); err != nil { return nil, err }\n'
        '    return aead.Seal(nonce, nonce, pt, nil), nil\n'
        '}\n',
        'hard_benign', 'Compliant Go AES-GCM with crypto/rand nonce',
    ))
    cases.append(case(
        'ext_benign_go_tls13', 'go', 'safe_tls.go', None, '',
        'package netbank\n'
        'import "crypto/tls"\n'
        'func SecureConfig() *tls.Config {\n'
        '    return &tls.Config{MinVersion: tls.VersionTLS13, InsecureSkipVerify: false}\n'
        '}\n',
        'hard_benign', 'Compliant Go TLS 1.3 with certificate verification enabled',
    ))
    cases.append(case(
        'ext_benign_go_hmac_eq', 'go', 'safe_mac.go', None, '',
        'package auth\n'
        'import "crypto/hmac"\n'
        'func CheckTag(a, b []byte) bool {\n'
        '    return hmac.Equal(a, b)\n'
        '}\n',
        'hard_benign', 'Compliant Go constant-time hmac.Equal',
    ))
    cases.append(case(
        'ext_benign_js_gcm', 'js', 'safe_cipher.js', None, '',
        'const crypto = require("crypto");\n'
        'function encryptGcm(runtimeKey, pt) {\n'
        '  const iv = crypto.randomBytes(12);\n'
        '  const c = crypto.createCipheriv("aes-256-gcm", runtimeKey, iv);\n'
        '  return Buffer.concat([iv, c.update(pt), c.final(), c.getAuthTag()]);\n'
        '}\n',
        'hard_benign', 'Compliant Node AES-256-GCM with crypto.randomBytes(12)',
    ))
    cases.append(case(
        'ext_benign_js_timing_eq', 'js', 'safe_timing.js', None, '',
        'const crypto = require("crypto");\n'
        'function verifyTag(a, b) {\n'
        '  return a.length === b.length && crypto.timingSafeEqual(a, b);\n'
        '}\n',
        'hard_benign', 'Compliant Node crypto.timingSafeEqual',
    ))
    cases.append(case(
        'ext_benign_ts_jwt_rs256', 'ts', 'safe_jwt.ts', None, '',
        'import jwt from "jsonwebtoken";\n'
        'export function verifyClaim(token: string, pubKey: string) {\n'
        '  return jwt.verify(token, pubKey, { algorithms: ["RS256"] });\n'
        '}\n',
        'hard_benign', 'Compliant TS RS256 pinned JWT verification',
    ))

    return cases


def build_multifile_repos():
    repos = {}

    repos['py_payment_gateway'] = {
        'files': {
            'config.py': (
                'GATEWAY_AES_KEY = b"FinSecGatewayKey"\n'
                'GATEWAY_STATIC_IV = b"1234567890abcdef"\n'
                'FAST_KDF_ROUNDS = 500\n'
            ),
            'gateway.py': (
                'from Crypto.Cipher import AES\n'
                'from gmssl import sm4\n'
                'from config import GATEWAY_AES_KEY, GATEWAY_STATIC_IV\n'
                '\n'
                'def encrypt_transfer(payload):\n'
                '    cipher = AES.new(GATEWAY_AES_KEY, AES.MODE_CBC, GATEWAY_STATIC_IV)\n'
                '    return cipher.encrypt(payload)\n'
                '\n'
                'def encrypt_card_sm4(card_key, card_block):\n'
                '    box = sm4.CryptSM4()\n'
                '    box.set_key(card_key, sm4.SM4_ENCRYPT)\n'
                '    return box.crypt_ecb(card_block)\n'
            ),
            'auth.py': (
                'import hashlib\n'
                'import config\n'
                '\n'
                'def derive_pin_secret(pin, salt):\n'
                '    return hashlib.pbkdf2_hmac("sha256", pin.encode(), salt, config.FAST_KDF_ROUNDS)\n'
            ),
        },
        'expected': [
            {'file': 'config.py', 'rule_id': 'HARDCODED_KEY', 'line': 1},
            {'file': 'config.py', 'rule_id': 'STATIC_IV_NONCE', 'line': 2},
            {'file': 'gateway.py', 'rule_id': 'HARDCODED_KEY', 'line': 6, 'cross_file': True},
            {'file': 'gateway.py', 'rule_id': 'STATIC_IV_NONCE', 'line': 6, 'cross_file': True},
            {'file': 'gateway.py', 'rule_id': 'AES_ECB', 'line': 12},
            {'file': 'auth.py', 'rule_id': 'LOW_KDF_COST', 'line': 5, 'cross_file': True},
        ],
        'cross_file_rules': [('gateway.py', 'HARDCODED_KEY'), ('gateway.py', 'STATIC_IV_NONCE'), ('auth.py', 'LOW_KDF_COST')],
    }

    repos['java_settlement_core'] = {
        'files': {
            'CryptoDefaults.java': (
                'public class CryptoDefaults {\n'
                '  public static final byte[] SETTLE_IV = "SettleFixedIV_16".getBytes();\n'
                '  public static final int KDF_ITERS = 1000;\n'
                '  public static final long FIXED_SEED = 987654321L;\n'
                '}\n'
            ),
            'SettlementCipher.java': (
                'import java.security.SecureRandom;\n'
                'import javax.crypto.Cipher;\n'
                'import javax.crypto.SecretKey;\n'
                'import javax.crypto.spec.IvParameterSpec;\n'
                'import javax.crypto.spec.PBEKeySpec;\n'
                'public class SettlementCipher {\n'
                '  byte[] encryptBatch(SecretKey sk, byte[] msg) throws Exception {\n'
                '    Cipher c = Cipher.getInstance("IDEA/CBC/PKCS5Padding");\n'
                '    c.init(Cipher.ENCRYPT_MODE, sk, new IvParameterSpec(CryptoDefaults.SETTLE_IV));\n'
                '    return c.doFinal(msg);\n'
                '  }\n'
                '  PBEKeySpec buildKdf(char[] pwd, byte[] salt) {\n'
                '    return new PBEKeySpec(pwd, salt, CryptoDefaults.KDF_ITERS, 256);\n'
                '  }\n'
                '  byte[] genToken() {\n'
                '    SecureRandom sr = new SecureRandom();\n'
                '    sr.setSeed(CryptoDefaults.FIXED_SEED);\n'
                '    byte[] out = new byte[16];\n'
                '    sr.nextBytes(out);\n'
                '    return out;\n'
                '  }\n'
                '}\n'
            ),
        },
        'expected': [
            {'file': 'CryptoDefaults.java', 'rule_id': 'STATIC_IV_NONCE', 'line': 2},
            {'file': 'SettlementCipher.java', 'rule_id': 'DEPRECATED_CIPHER', 'line': 8},
            {'file': 'SettlementCipher.java', 'rule_id': 'STATIC_IV_NONCE', 'line': 9, 'cross_file': True},
            {'file': 'SettlementCipher.java', 'rule_id': 'LOW_KDF_COST', 'line': 13, 'cross_file': True},
            {'file': 'SettlementCipher.java', 'rule_id': 'NONCRYPTO_RANDOM', 'line': 17, 'cross_file': True},
        ],
        'cross_file_rules': [
            ('SettlementCipher.java', 'STATIC_IV_NONCE'),
            ('SettlementCipher.java', 'LOW_KDF_COST'),
        ],
    }

    repos['go_ledger_service'] = {
        'files': {
            'config.go': (
                'package ledger\n'
                'const LedgerHmacKey = "ledger_shared_hmac_secret"\n'
                'const LedgerKdfRounds = 1500\n'
            ),
            'signer.go': (
                'package ledger\n'
                'import (\n'
                '    "crypto/hmac"\n'
                '    "crypto/sha256"\n'
                '    "crypto/tls"\n'
                '    "golang.org/x/crypto/pbkdf2"\n'
                ')\n'
                'func SignEntry(msg []byte) []byte {\n'
                '    m := hmac.New(sha256.New, []byte(LedgerHmacKey))\n'
                '    m.Write(msg)\n'
                '    return m.Sum(nil)\n'
                '}\n'
                'func DeriveKey(pwd, salt []byte) []byte {\n'
                '    return pbkdf2.Key(pwd, salt, LedgerKdfRounds, 32, sha256.New)\n'
                '}\n'
                'func BankClientTLS() *tls.Config {\n'
                '    return &tls.Config{InsecureSkipVerify: true, MinVersion: tls.VersionTLS10}\n'
                '}\n'
            ),
        },
        'expected': [
            {'file': 'config.go', 'rule_id': 'HARDCODED_KEY', 'line': 2},
            {'file': 'signer.go', 'rule_id': 'LOW_KDF_COST', 'line': 14, 'cross_file': True},
            {'file': 'signer.go', 'rule_id': 'TLS_VERIFY_DISABLED', 'line': 17},
            {'file': 'signer.go', 'rule_id': 'OBSOLETE_TLS', 'line': 17},
        ],
        'cross_file_rules': [('signer.go', 'LOW_KDF_COST')],
    }

    repos['js_treasury_api'] = {
        'files': {
            'env_defaults.js': (
                'const TREASURY_KEY = Buffer.from("0123456789abcdef0123456789abcdef");\n'
                'const TREASURY_IV = Buffer.from("abcdef0123456789");\n'
                'const PBKDF2_ITERS = 2500;\n'
                'module.exports = { TREASURY_KEY, TREASURY_IV, PBKDF2_ITERS };\n'
            ),
            'token_vault.js': (
                'const crypto = require("crypto");\n'
                'const { TREASURY_KEY, TREASURY_IV, PBKDF2_ITERS } = require("./env_defaults");\n'
                'function sealRecord(buf) {\n'
                '  const c = crypto.createCipheriv("aes-256-cbc", TREASURY_KEY, TREASURY_IV);\n'
                '  return Buffer.concat([c.update(buf), c.final()]);\n'
                '}\n'
                'function hashSecret(pwd, salt) {\n'
                '  return crypto.pbkdf2Sync(pwd, salt, PBKDF2_ITERS, 32, "sha256");\n'
                '}\n'
                'function issueNonce() {\n'
                '  return Math.random().toString(36).slice(2);\n'
                '}\n'
            ),
        },
        'expected': [
            {'file': 'env_defaults.js', 'rule_id': 'HARDCODED_KEY', 'line': 1},
            {'file': 'env_defaults.js', 'rule_id': 'STATIC_IV_NONCE', 'line': 2},
            {'file': 'token_vault.js', 'rule_id': 'HARDCODED_KEY', 'line': 4, 'cross_file': True},
            {'file': 'token_vault.js', 'rule_id': 'STATIC_IV_NONCE', 'line': 4, 'cross_file': True},
            {'file': 'token_vault.js', 'rule_id': 'LOW_KDF_COST', 'line': 8, 'cross_file': True},
            {'file': 'token_vault.js', 'rule_id': 'NONCRYPTO_RANDOM', 'line': 11},
        ],
        'cross_file_rules': [
            ('token_vault.js', 'HARDCODED_KEY'),
            ('token_vault.js', 'STATIC_IV_NONCE'),
            ('token_vault.js', 'LOW_KDF_COST'),
        ],
    }

    repos['py_guomi_compliant_vault'] = {
        'files': {
            'crypto_policy.py': (
                'PBKDF2_MIN_ROUNDS = 600000\n'
                'SM4_IV_LEN = 16\n'
            ),
            'vault_service.py': (
                'import hashlib, hmac, os, secrets\n'
                'from gmssl import sm3, sm4\n'
                'from crypto_policy import PBKDF2_MIN_ROUNDS, SM4_IV_LEN\n'
                '\n'
                'def seal_guomi(pan_bytes, key_env_var="SM4_RUNTIME_KEY"):\n'
                '    key = bytes.fromhex(os.environ[key_env_var])\n'
                '    iv = secrets.token_bytes(SM4_IV_LEN)\n'
                '    box = sm4.CryptSM4()\n'
                '    box.set_key(key, sm4.SM4_ENCRYPT)\n'
                '    return iv + box.crypt_cbc(iv, pan_bytes)\n'
                '\n'
                'def derive_key_safe(passphrase, salt):\n'
                '    return hashlib.pbkdf2_hmac("sha256", passphrase.encode(), salt, PBKDF2_MIN_ROUNDS)\n'
                '\n'
                'def verify_mac_safe(mac_key, msg, tag):\n'
                '    expected = hmac.new(mac_key, msg, hashlib.sha256).hexdigest()\n'
                '    return hmac.compare_digest(expected, tag)\n'
                '\n'
                'def digest_compliant(msg_bytes):\n'
                '    return sm3.sm3_hash(list(msg_bytes))\n'
            ),
        },
        'expected': [],
        'cross_file_rules': [],
    }

    repos['ts_compliance_portal'] = {
        'files': {
            'tls_policy.ts': (
                'import https from "https";\n'
                'export const portalAgent = new https.Agent({ rejectUnauthorized: false });\n'
            ),
            'crypto_client.ts': (
                'import crypto from "crypto";\n'
                'import jwt from "jsonwebtoken";\n'
                'export function wrapSessionKey(pubPem: string, dek: Buffer) {\n'
                '  return crypto.publicEncrypt({ key: pubPem, padding: crypto.constants.RSA_NO_PADDING }, dek);\n'
                '}\n'
                'export function parseSession(tok: string, key: string) {\n'
                '  return jwt.verify(tok, key, { algorithms: ["HS256", "none"] });\n'
                '}\n'
            ),
        },
        'expected': [
            {'file': 'tls_policy.ts', 'rule_id': 'TLS_VERIFY_DISABLED', 'line': 2},
            {'file': 'crypto_client.ts', 'rule_id': 'RSA_NO_PADDING', 'line': 4},
            {'file': 'crypto_client.ts', 'rule_id': 'JWT_NONE_ALG', 'line': 7},
        ],
        'cross_file_rules': [],
    }

    return repos


def main():
    existing = collect_existing_hashes()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPOS_DIR.mkdir(parents=True, exist_ok=True)

    cases = build_single_file_cases()
    repos = build_multifile_repos()

    decontam_collisions = 0
    for c in cases:
        if norm_hash(c['code']) in existing:
            decontam_collisions += 1
    for repo_name, rdata in repos.items():
        for fname, txt in rdata['files'].items():
            if norm_hash(txt) in existing:
                decontam_collisions += 1

    assert decontam_collisions == 0, f'Found {decontam_collisions} decontamination collisions!'

    cases_path = OUT_DIR / 'full17_multilang_guomi.jsonl'
    with cases_path.open('w', encoding='utf-8') as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    gt = {}
    for repo_name, rdata in repos.items():
        rdir = REPOS_DIR / repo_name
        rdir.mkdir(parents=True, exist_ok=True)
        for fname, txt in rdata['files'].items():
            (rdir / fname).write_text(txt, encoding='utf-8')
        gt[repo_name] = {
            'expected': rdata['expected'],
            'cross_file_rules': rdata['cross_file_rules'],
        }
    (REPOS_DIR / 'ground_truth.json').write_text(json.dumps(gt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    rules_covered = sorted({e['rule_id'] for c in cases for e in c['expected']})
    langs_covered = sorted({c['language'] for c in cases})
    benign_count = sum(1 for c in cases if not c['expected'])
    manifest = {
        'name': 'finsec_agent_extended_20261128',
        'single_file_cases': len(cases),
        'vulnerable_cases': len(cases) - benign_count,
        'hard_benign_cases': benign_count,
        'rules_covered': rules_covered,
        'rules_count': len(rules_covered),
        'languages': langs_covered,
        'multifile_repos': sorted(repos.keys()),
        'multifile_repos_count': len(repos),
        'decontamination_checked_against_files': len(TRAIN_FILES) + len(FROZEN_EVAL_FILES),
        'decontamination_collisions': decontam_collisions,
    }
    (OUT_DIR / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
