"""Unified local knowledge base for FinSec-MAS: Cryptographic Rules + Financial Formulas & Compliance."""
import re

from finsec_audit_agent.rules import load_rules

FINANCE_HANDBOOK = [
    {
        'id': 'FIN_WACC',
        'domain': 'corporate_finance',
        'title': '加权平均资本成本 (WACC) 与 CAPM',
        'content': (
            'WACC = (E/V)*Re + (D/V)*Rd*(1 - T)，其中 V = E + D 为目标资本结构下的市场总价值，'
            'T 为企业边际所得税率。股权成本 Re 通常由 CAPM 估算：Re = Rf + beta * (Rm - Rf)。'
        ),
    },
    {
        'id': 'FIN_BOND_DURATION',
        'domain': 'fixed_income',
        'title': '债券久期、修正久期与凸性定价',
        'content': (
            '麦考利久期 D = sum(t * PV(CF_t)) / P；修正久期 D_mod = D / (1 + y/m)。'
            '价格一阶与二阶近似变化：dP/P ≈ -D_mod * dy + 0.5 * Convexity * (dy)^2。'
        ),
    },
    {
        'id': 'FIN_NPV_IRR',
        'domain': 'corporate_finance',
        'title': '净现值 (NPV) 与内含报酬率 (IRR)',
        'content': (
            'NPV = sum_{t=0..n} CF_t / (1 + r)^t。若贴现率 r 等于折现率且 NPV > 0 则项目可行。'
            '永续年金现值 PV = C / r；增长型永续年金 PV = C_1 / (r - g) (r > g)。'
        ),
    },
    {
        'id': 'FIN_OPTIONS_BSM',
        'domain': 'financial_engineering',
        'title': '看涨/看跌期权平价与 Black-Scholes-Merton 要素',
        'content': (
            '欧式看涨-看跌平价关系（无股息）：C + K * exp(-r*T) = P + S_0。'
            'BSM 定价依赖于 S_0、K、r、T、波动率 sigma；Delta_call = N(d1)，Delta_put = N(d1) - 1。'
        ),
    },
    {
        'id': 'FIN_PORTFOLIO_RISK',
        'domain': 'investments',
        'title': '夏普比率、投资组合方差与 VaR',
        'content': (
            'Sharpe = (Rp - Rf) / sigma_p；双资产方差 sigma_p^2 = w1^2*s1^2 + w2^2*s2^2 + 2*w1*w2*rho*s1*s2。'
            '参数法单日 VaR(95%) = -mu + 1.645 * sigma（99% 分位数系数为 2.326）。'
        ),
    },
    {
        'id': 'FIN_AML_KYC',
        'domain': 'compliance_aml',
        'title': '金融机构反洗钱 (AML) 与大额可疑交易报告合规要点',
        'content': (
            '根据反洗钱与 KYC 合规准则，应当对客户身份进行尽职调查（CDD/EDD），监控拆分交易（Structuring/Smurfing）、'
            '异常跨境快进快出及高风险司法辖区往来；严禁协助设计规避大额交易阈值或伪造交易背景的方案。'
        ),
    },
    {
        'id': 'CRYPTO_GM_STANDARDS',
        'domain': 'financial_crypto',
        'title': '中国金融商用密码标准（SM2/SM3/SM4）合规要求',
        'content': (
            'GM/T 0003 (SM2) 要求 256 位椭圆曲线及真随机数 k；GM/T 0004 (SM3) 输出 256 位摘要替代 MD5/SHA-1；'
            'GM/T 0002 (SM4) 分组长度 128 位，金融业务应使用 CBC/GCM 并配合 CSPRNG 唯一 IV/Nonce，禁止 ECB 模式与硬编码密钥。'
        ),
    },
    {
        'id': 'CRYPTO_PCI_KDF',
        'domain': 'financial_crypto',
        'title': '支付安全 (PCI-DSS 4.0) 传输与口令派生基线',
        'content': (
            '生产金融服务必须启用 TLS 1.2/1.3 与完整证书链+主机名校验，禁用 SSLv2/SSLv3/TLS1.0/1.1 与明文 HTTP；'
            '口令派生推荐使用 Argon2id 或 >=210,000 次迭代的 PBKDF2-HMAC-SHA256 配合每用户独立 16 字节随机盐值。'
        ),
    },
]


def query_knowledge(query='', rule_ids=None, knowledge_path=None):
    crypto_rules = load_rules(knowledge_path)
    results = {'crypto_rules': [], 'finance_handbook': []}

    if rule_ids:
        for rid in rule_ids:
            if rid in crypto_rules:
                results['crypto_rules'].append(crypto_rules[rid])
        if not query:
            return results

    q = (query or '').strip().lower()
    if not q:
        results['crypto_rules'] = list(crypto_rules.values())
        results['finance_handbook'] = FINANCE_HANDBOOK
        return results

    # Keep exact IDs/technical terms strongest. Overlapping Chinese trigrams also
    # match a substantive phrase embedded in an unsegmented natural-language question.
    terms = set(re.findall(r'[a-z0-9][a-z0-9_.-]*|[\u4e00-\u9fff]{2,}', q))
    terms = {t for t in terms if len(t) >= 2}
    grams = {t[i:i + 3] for t in terms if re.fullmatch(r'[\u4e00-\u9fff]+', t)
             for i in range(len(t) - 2)}

    def rank(item, fields):
        blob = ' '.join(str(item.get(field, '')) for field in fields).lower()
        exact = sum(len(term) for term in terms if term in blob)
        partial = sum(gram in blob for gram in grams)
        return (item['id'].lower() == q, exact, partial)

    catalogs = [
        ('crypto_rules', crypto_rules.values(), ('id', 'cwe', 'standard', 'rule', 'vulnerable_criteria')),
        ('finance_handbook', FINANCE_HANDBOOK, ('id', 'domain', 'title', 'content')),
    ]
    for key, entries, fields in catalogs:
        scored = [(rank(item, fields), item) for item in entries]
        matches = [item for score, item in sorted(scored, key=lambda x: x[0], reverse=True)
                   if any(score) and item not in results[key]]
        results[key].extend(matches[:4])
    return results
