"""Cryptographic misuse rule catalog for FinSec Audit Agent.

Preserves all 17 competition rule IDs from stage2_agent_holdout_20261107_v1/knowledge.json
with structured vulnerability criteria, benign exceptions, CWE/standard mappings,
and actionable remediation templates.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KNOWLEDGE_PATH = ROOT / 'knowledge/finsec_rules.json'

RULE_ENRICHMENTS = {
    'WEAK_HASH': {
        'cwe': 'CWE-328',
        'standard': 'NIST SP 800-131A / GM/T 0004 (SM3)',
        'vulnerable_criteria': '使用 MD5 或 SHA-1 进行口令派生、数字签名、证书/消息完整性校验、HMAC 认证、防篡改令牌生成或敏感数据摘要。',
        'benign_exceptions': '仅用于非安全场景的缓存键、去重指纹、非对抗文件 ETag/分片标识，且代码明确不承担抗碰撞或认证职责。',
        'fix': '迁移到 SHA-256/SHA-3（或国密 SM3）及 HMAC-SHA256；口令存储须使用 Argon2id/scrypt/高迭代 PBKDF2。',
    },
    'AES_ECB': {
        'cwe': 'CWE-327',
        'standard': 'NIST SP 800-38A / GM/T 0002 (SM4-GCM/CBC)',
        'vulnerable_criteria': '显式使用 ECB 模式（AES.MODE_ECB、AES/ECB/*、aes-*-ecb、SM4/ECB），或在 Java JCA 中仅传入裸算法名 "AES"（默认等价于 AES/ECB/PKCS5Padding）。',
        'benign_exceptions': '单块随机密钥包装且明确无多块明文模式泄露的受限密钥封装场景除外；常规数据加密均应禁用 ECB。',
        'fix': '改为带认证的加密模式（AES-GCM / ChaCha20-Poly1305 / SM4-GCM），并为每次加密生成唯一随机 nonce。',
    },
    'STATIC_IV_NONCE': {
        'cwe': 'CWE-329',
        'standard': 'NIST SP 800-38D',
        'vulnerable_criteria': '在 CBC、CFB、OFB、CTR 或 GCM 模式中使用硬编码常量、全零字节串（如 b"\\x00"*16、new byte[16]）、固定字符串或重复复用的 IV/Nonce。',
        'benign_exceptions': '每次加密调用前使用 os.urandom / secrets.token_bytes / SecureRandom 动态生成随机 IV/Nonce，或将随机生成的值与密文拼接传输。',
        'fix': '每次加密通过密码学安全随机源生成唯一 IV/Nonce，随密文一起存储或传输，禁止在同密钥下复用 GCM nonce。',
    },
    'NONCRYPTO_RANDOM': {
        'cwe': 'CWE-338',
        'standard': 'CWE-338 / NIST SP 800-90A',
        'vulnerable_criteria': '使用普通伪随机数生成器（Python random、JS Math.random()、Java java.util.Random）或固定种子的 SecureRandom.setSeed(const) 生成密钥、IV、盐值、OTP、密码重置令牌或会话 ID。',
        'benign_exceptions': '用于蒙特卡洛仿真、AB 抽样、UI 动画、列表洗牌、测试样例数据等非安全用途。',
        'fix': '改用操作系统级 CSPRNG：Python secrets / os.urandom、Java new SecureRandom()（不设固定种子）、JS crypto.randomBytes。',
    },
    'SHORT_RSA': {
        'cwe': 'CWE-326',
        'standard': 'NIST SP 800-57 Part 1',
        'vulnerable_criteria': 'RSA 密钥长度小于 2048 位（如 512、768、1024 位）用于签名、加密或密钥交换。',
        'benign_exceptions': '密钥长度 >= 2048 位（如 2048、3072、4096）或采用 ECDSA P-256 / Ed25519 / SM2 256 位曲线。',
        'fix': '将 RSA 密钥长度提升至至少 2048 位（推荐 3072 位）或迁移到安全的椭圆曲线算法（P-256 / SM2）。',
    },
    'TLS_VERIFY_DISABLED': {
        'cwe': 'CWE-295',
        'standard': 'RFC 8446 / OWASP MASVS',
        'vulnerable_criteria': '显式关闭 TLS 证书链或主机名校验（requests verify=False、ssl._create_unverified_context、CERT_NONE、Node rejectUnauthorized:false、Go InsecureSkipVerify:true、Java 空 TrustManager 或永远返回 true 的 HostnameVerifier）。',
        'benign_exceptions': '明确启用证书校验（verify=True 或指定可信 CA 路径）、合法配置系统信任库。',
        'fix': '恢复完整证书链与主机名校验，配置受信任的私有 CA 证书而非全局禁用验证。',
    },
    'LOW_KDF_COST': {
        'cwe': 'CWE-916',
        'standard': 'OWASP Password Storage Cheat Sheet',
        'vulnerable_criteria': 'PBKDF2/PBE 迭代次数低于安全基线（<10000 或明显偏低），或使用硬编码/全零/固定盐值进行口令派生。',
        'benign_exceptions': 'PBKDF2-HMAC-SHA256 迭代次数充足（>=210000，最低至少 >=10000 视场景基线）且使用每用户独立随机盐值，或使用高内存参数的 Argon2id/scrypt。',
        'fix': '将 PBKDF2-HMAC-SHA256 迭代次数提高至 OWASP 建议值（如 600,000 次）或迁移至 Argon2id，并使用 CSPRNG 生成每用户独立盐值。',
    },
    'HARDCODED_KEY': {
        'cwe': 'CWE-321',
        'standard': 'NIST SP 800-57 / CWE-321',
        'vulnerable_criteria': '在源码中直接硬编码对称加密密钥或 HMAC 密钥（如 AES.new(b"..."), SecretKeySpec("...".getBytes(), "AES")，或赋值给 *key* 的字面量字节/字符串）。',
        'benign_exceptions': '从环境变量 os.environ / KMS / KeyStore / Vault 读取密钥，或变量名仅作配置键名/提示文本而不含真实密钥字面量。',
        'fix': '将密钥移出代码仓库，改为从 KMS/HSM/安全配置中心动态注入并建立密钥轮换机制。',
    },
    'HARDCODED_SECRET': {
        'cwe': 'CWE-798',
        'standard': 'OWASP Top 10 A07 / CWE-798',
        'vulnerable_criteria': '在源码中硬编码生产密码、KeyStore 密码、PBE 口令、API Secret、JWT 签名密钥或认证凭据字面量。',
        'benign_exceptions': '从环境变量、密钥管理服务读取，或仅为非敏感字段名/占位提示符而非硬编码凭据值。',
        'fix': '通过凭据管理服务或受控环境变量注入敏感口令与密钥，并立即吊销已泄露凭据。',
    },
    'NON_CONSTANT_TIME_COMPARE': {
        'cwe': 'CWE-208',
        'standard': 'CWE-208',
        'vulnerable_criteria': '使用普通 == / != / .equals() / Arrays.equals() 直接比对 HMAC、MAC、数字签名、认证令牌或口令摘要，导致时序侧信道泄露。',
        'benign_exceptions': '普通业务逻辑字符串/枚举/状态码/非敏感 ID 比较，或已经改用 hmac.compare_digest / MessageDigest.isEqual / crypto.timingSafeEqual。',
        'fix': '对所有敏感摘要、MAC、签名和令牌比对统一使用恒定时间比较函数（如 hmac.compare_digest、MessageDigest.isEqual）。',
    },
    'JWT_NONE_ALG': {
        'cwe': 'CWE-347',
        'standard': 'RFC 8725 (JWT Best Current Practices)',
        'vulnerable_criteria': 'JWT 验签允许 "none" 算法或直接信任令牌头部声明的 alg（未白名单限定 algorithms），导致攻击者可伪造无签名令牌。',
        'benign_exceptions': '显式限定受信任的单一算法白名单（如 algorithms=["RS256"] 或 ["HS256"]）并强制验签。',
        'fix': '服务端显式固定允许的签名算法白名单（禁止 "none" 及对称/非对称混用），并强制验证签名。',
    },
    'JWT_NO_VERIFY': {
        'cwe': 'CWE-347',
        'standard': 'RFC 8725 / CWE-347',
        'vulnerable_criteria': '在认证或授权决策路径中关闭 JWT 签名验证（如 verify_signature=False、verify=False，或仅调用 jwt.decode() 而不验签）。',
        'benign_exceptions': '严格开启签名、过期时间与受众校验，或仅在非授权日志观测场景读取未信载荷且后续仍有严格验签。',
        'fix': '在任何认证授权决策前强制开启 JWT 签名、exp、iss、aud 完整校验。',
    },
    'RSA_NO_PADDING': {
        'cwe': 'CWE-780',
        'standard': 'RFC 8017 (PKCS #1 v2.2)',
        'vulnerable_criteria': '生产 RSA 加解密采用无填充裸 RSA（NoPadding / RSA_NO_PADDING / 手写 pow(m, e, n) 加密），易受确定性加密与同态延展性攻击。',
        'benign_exceptions': '教学演示或使用 OAEP（OAEPWithSHA-256AndMGF1Padding）等安全填充方案。',
        'fix': 'RSA 加密统一使用 OAEP（如 RSA/ECB/OAEPWithSHA-256AndMGF1Padding），签名使用 RSA-PSS。',
    },
    'RSA_PKCS1V15': {
        'cwe': 'CWE-780',
        'standard': 'RFC 8017 / Bleichenbacher Defense',
        'vulnerable_criteria': '将过时且易受填充预言机攻击的 RSA PKCS#1 v1.5 用于加密/解密（PKCS1Padding、PKCS1v15 加密）。',
        'benign_exceptions': '仅用于遗留协议互操作签名验证且无解密预言机暴露，或明确使用 OAEP / PSS。',
        'fix': '新系统与加密场景迁移至 RSA-OAEP（SHA-256）或混合加密方案。',
    },
    'OBSOLETE_TLS': {
        'cwe': 'CWE-326',
        'standard': 'RFC 8996 / PCI-DSS 4.0',
        'vulnerable_criteria': '显式启用或指定已淘汰的 SSLv2/SSLv3/TLSv1.0/TLSv1.1 协议，或在支付/认证通信中使用明文 http:// 端点。',
        'benign_exceptions': '强制使用 TLSv1.2 或 TLSv1.3（如 TLSv1.3 / PROTOCOL_TLS_CLIENT + minimum_version=TLSv1_2）及 https://。',
        'fix': '禁用 SSLv2/SSLv3/TLS 1.0/TLS 1.1 及明文 HTTP，强制启用 TLS 1.2 及以上版本。',
    },
    'DEPRECATED_CIPHER': {
        'cwe': 'CWE-327',
        'standard': 'NIST SP 800-131A Rev. 2',
        'vulnerable_criteria': '使用已被密码学界弃用的对称分组或流密码算法（DES、3DES/DESede、RC2、RC4/ARC4、Blowfish）。',
        'benign_exceptions': '仅作为注释说明、迁移黑名单配置项，或实际使用 AES-128/256-GCM / ChaCha20 / SM4。',
        'fix': '全面替换为 AES-256-GCM、ChaCha20-Poly1305 或国密 SM4-GCM。',
    },
    'WEAK_CIPHER': {
        'cwe': 'CWE-327',
        'standard': 'NIST SP 800-131A / CWE-327',
        'vulnerable_criteria': '使用弱密码算法或危险默认模式/短密钥参数（如 DES/RC4/Blowfish、裸 "AES" 默认 ECB、过弱密码配置）。',
        'benign_exceptions': '使用参数合规的强密码算法（AES-128/256-GCM、ChaCha20-Poly1305、SM4-GCM+随机IV）。',
        'fix': '升级到经过审查的认证加密算法和合规密钥长度。',
    },
}


def load_rules(knowledge_path=None):
    path = Path(knowledge_path) if knowledge_path else DEFAULT_KNOWLEDGE_PATH
    base_rules = json.loads(path.read_text(encoding='utf-8'))
    enriched = {}
    for item in base_rules:
        rid = item['id']
        extra = RULE_ENRICHMENTS.get(rid, {})
        enriched[rid] = {
            'id': rid,
            'cwe': item.get('cwe') or extra.get('cwe', ''),
            'standard': extra.get('standard', ''),
            'rule': item['rule'],
            'vulnerable_criteria': extra.get('vulnerable_criteria', item['rule']),
            'benign_exceptions': extra.get('benign_exceptions', '常规安全实现或非安全用途。'),
            'fix': extra.get('fix', '按现行密码学最佳实践升级并审查参数。'),
        }
    return enriched
