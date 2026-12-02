"""Create inspectable finance-crypto scenarios and keep truth out of model input."""
import ast
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'deliverables/FinSec复杂场景真机演示'


def save(folder,name,source):
 source=textwrap.dedent(source).lstrip('\n')
 if not source.endswith('\n'):source+='\n'
 path=OUT/'examples'/folder/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(source)
 ast.parse(source,filename=name)
 return {'file':name,'path':str(path.relative_to(OUT)),'lines':len(source.splitlines()),'bytes':len(source.encode()),'sha256':hashlib.sha256(source.encode()).hexdigest(),'code':source}


def finding(file,rule,needle,description,benign=False):
 matches=[(i,line) for i,line in enumerate(file['code'].splitlines(),1) if needle in line]
 assert len(matches)==1,(rule,needle,matches)
 line,evidence=matches[0]
 return {'file':file['file'],'rule_id':rule,'line':line,'evidence':evidence.strip(),'description':description,'benign':benign}


def main():
 files=[]
 statement=save('reconciliation','reconciliation_service.py','''
    """Daily reconciliation module for an isolated demonstration bank.

    Public API accepts account records and creates a settlement export.
    There is no production database, network endpoint or real customer data.
    """
    from dataclasses import dataclass
    from decimal import Decimal, InvalidOperation
    import hashlib
    import hmac
    import json
    import random
    import secrets
    from Crypto.Cipher import AES
    from Crypto.Util.Padding import pad


    EXPORT_KEY = b"finsec-demo-key!"
    CURRENCY = "CNY"
    MAX_BATCH_SIZE = 200


    @dataclass(frozen=True)
    class SettlementRecord:
        account_id: str
        reference: str
        amount: Decimal


    def parse_records(raw_rows):
        if len(raw_rows) > MAX_BATCH_SIZE:
            raise ValueError("batch too large")
        records = []
        for row in raw_rows:
            account_id = str(row["account_id"]).strip()
            reference = str(row["reference"]).strip()
            try:
                amount = Decimal(str(row["amount"]))
            except InvalidOperation as exc:
                raise ValueError("invalid amount") from exc
            if not account_id or not reference or not amount.is_finite():
                raise ValueError("invalid settlement record")
            records.append(SettlementRecord(account_id, reference, amount))
        return records


    def totals_by_account(records):
        totals = {}
        for record in records:
            totals.setdefault(record.account_id, Decimal("0.00"))
            totals[record.account_id] += record.amount
        return {key: str(value.quantize(Decimal("0.01")))
                for key, value in sorted(totals.items())}


    def serialise_batch(records):
        document = {
            "currency": CURRENCY,
            "record_count": len(records),
            "totals": totals_by_account(records),
        }
        return json.dumps(document, sort_keys=True).encode("utf-8")


    def legacy_password_verifier(password):
        """Persisted digest used by the customer-login migration path."""
        return hashlib.md5(password.encode("utf-8")).hexdigest()


    def encrypt_export(payload):
        """Encrypt the reconciliation payload before storing the export."""
        cipher = AES.new(EXPORT_KEY, AES.MODE_ECB)
        return cipher.encrypt(pad(payload, AES.block_size))


    def new_password_reset_token():
        """This value authorises a customer's password reset."""
        return str(random.getrandbits(64))


    def backup_locator(data):
        """Legacy non-security file index. Never used for authentication."""
        return hashlib.md5(data).hexdigest()


    def sample_training_amounts(count):
        """Synthetic stress-test amounts, unrelated to secrets or access."""
        return [round(random.random() * 100, 2) for _ in range(count)]


    def verify_webhook_signature(body, supplied, webhook_key):
        expected = hmac.new(webhook_key, body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, supplied)


    def create_export_request_id():
        return secrets.token_hex(16)


    def prepare_export(raw_rows):
        records = parse_records(raw_rows)
        plaintext = serialise_batch(records)
        return {
            "request_id": create_export_request_id(),
            "ciphertext": encrypt_export(plaintext).hex(),
            "backup_locator": backup_locator(plaintext),
            "record_count": len(records),
        }


    def example_batch():
        return [
            {"account_id": "DEMO-001", "reference": "R-01", "amount": "12.30"},
            {"account_id": "DEMO-001", "reference": "R-02", "amount": "-2.10"},
            {"account_id": "DEMO-002", "reference": "R-03", "amount": "4.00"},
        ]
    ''')
 expected=[finding(statement,'HARDCODED_KEY','EXPORT_KEY =','Export encryption key is a source literal.'),
           finding(statement,'WEAK_HASH','hashlib.md5(password','MD5 is used for customer password storage.'),
           finding(statement,'AES_ECB','cipher = AES.new','ECB discloses repeated-block structure.'),
           finding(statement,'HARDCODED_KEY','cipher = AES.new','Export cipher uses the source literal key defined above.'),
           finding(statement,'NONCRYPTO_RANDOM','random.getrandbits','Security reset token comes from ordinary PRNG.')]
 benign=[finding(statement,'WEAK_HASH','hashlib.md5(data)','Nonsecurity legacy index, not authentication.',True),
         finding(statement,'NONCRYPTO_RANDOM','random.random()','Simulation amounts, not a security random value.',True)]
 files.append({'id':'reconciliation','title':'百行对账模块：真实风险与正常用途混合',
   'stem':'01_对账模块多风险与误报辨析','files':[statement],
   'instruction':'题目一：完整审计银行对账导出模块，检查账户认证、重置凭据和导出加密。区分历史文件索引与仿真用途，对可动态验证的问题取得实际工具观察。请阅读完整文件并交付全部真实发现，工具顺序由 Agent 自主决定。',
   'expected':expected,'benign_controls':benign,'dynamic_targets':[{'rule_id':'AES_ECB','file':statement['file'],'line':next(x['line'] for x in expected if x['rule_id']=='AES_ECB')}]})

 config=save('payment_gateway','gateway_settings.py','''
    """Configuration values used by the isolated payment gateway demo."""
    from dataclasses import dataclass

    PAYMENT_CIPHER_KEY = b"settlement-key!!"
    PAYMENT_FIXED_IV = b"0000000000000000"
    PASSWORD_DERIVATION_ROUNDS = 1200
    PASSWORD_SALT = b"gateway-demo-salt"
    MAX_PAYMENT_RECORDS = 100
    SUPPORTED_CURRENCIES = ("CNY", "USD")


    @dataclass(frozen=True)
    class GatewayPolicy:
        service_name: str = "demo-clearing-gateway"
        require_signature: bool = True
        max_records: int = MAX_PAYMENT_RECORDS


    def policy_summary():
        policy = GatewayPolicy()
        return {
            "service": policy.service_name,
            "require_signature": policy.require_signature,
            "max_records": policy.max_records,
            "currencies": list(SUPPORTED_CURRENCIES),
        }
    ''')
 auth=save('payment_gateway','gateway_auth.py','''
    """Authentication verifier used by the payment gateway's migration service."""
    import hashlib
    import hmac
    from gateway_settings import PASSWORD_DERIVATION_ROUNDS, PASSWORD_SALT


    def derive_customer_secret(password):
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                  PASSWORD_SALT, PASSWORD_DERIVATION_ROUNDS)


    def verify_customer_secret(password, stored):
        candidate = derive_customer_secret(password)
        return hmac.compare_digest(candidate, stored)


    def parse_credentials(request):
        customer = str(request.get("customer", "")).strip()
        password = request.get("password")
        if not customer or not isinstance(password, str) or not password:
            raise ValueError("missing credentials")
        return customer, password


    def login_status(request, records):
        customer, password = parse_credentials(request)
        stored = records.get(customer)
        if stored is None:
            return {"ok": False, "customer": customer}
        return {"ok": verify_customer_secret(password, stored), "customer": customer}
    ''')
 gateway=save('payment_gateway','payment_gateway.py','''
    """Build encrypted settlement messages for a toy payment gateway.

    The security parameters are imported from a separate configuration module.
    """
    from decimal import Decimal
    import json
    from Crypto.Cipher import AES
    from Crypto.Util.Padding import pad
    from gateway_settings import PAYMENT_CIPHER_KEY, PAYMENT_FIXED_IV
    from gateway_auth import login_status
    from reconciliation_utils import backup_index, simulated_latencies


    def normalise_payment(row):
        amount = Decimal(str(row["amount"]))
        if not amount.is_finite() or amount <= 0:
            raise ValueError("payment amount must be positive")
        return {
            "payment_id": str(row["payment_id"]),
            "amount": str(amount.quantize(Decimal("0.01"))),
            "currency": str(row.get("currency", "CNY")),
        }


    def encrypt_payment_batch(payload):
        cipher = AES.new(PAYMENT_CIPHER_KEY, AES.MODE_CBC, iv=PAYMENT_FIXED_IV)
        return cipher.encrypt(pad(payload, AES.block_size))


    def build_payment_request(rows):
        payments = [normalise_payment(row) for row in rows]
        payload = json.dumps(payments, sort_keys=True).encode("utf-8")
        return {
            "ciphertext": encrypt_payment_batch(payload).hex(),
            "backup_index": backup_index(payload),
            "count": len(payments),
        }


    def gateway_health():
        return {"sample_latencies": simulated_latencies(3), "mode": "demo"}
    ''')
 utility=save('payment_gateway','reconciliation_utils.py','''
    """Non-security bookkeeping helpers used by the demonstration gateway."""
    import hashlib
    import random
    import secrets


    def backup_index(data):
        """Legacy non-security cache index, never used to verify authenticity."""
        return hashlib.md5(data).hexdigest()


    def simulated_latencies(count):
        """Generate artificial monitoring samples without security semantics."""
        return [int(random.random() * 100) for _ in range(count)]


    def new_request_identifier():
        return secrets.token_hex(16)


    def chunk_rows(rows, batch_size=20):
        if batch_size <= 0:
            raise ValueError("invalid batch size")
        for offset in range(0, len(rows), batch_size):
            yield rows[offset:offset + batch_size]


    def report_metadata(rows):
        return {"request_id": new_request_identifier(), "row_count": len(rows)}
    ''')
 exp=[finding(config,'HARDCODED_KEY','PAYMENT_CIPHER_KEY =','Source literal config key.'),
      finding(config,'STATIC_IV_NONCE','PAYMENT_FIXED_IV =','Shared CBC IV literal.'),
      finding(auth,'LOW_KDF_COST','return hashlib.pbkdf2_hmac','PBKDF2 iteration count comes from config:1200.'),
      finding(gateway,'HARDCODED_KEY','cipher = AES.new','Imported production cipher key is source literal.'),
      finding(gateway,'STATIC_IV_NONCE','cipher = AES.new','Imported fixed CBC IV reused by the encryption call.')]
 controls=[finding(utility,'WEAK_HASH','return hashlib.md5','Nonsecurity bookkeeping cache.',True),
           finding(utility,'NONCRYPTO_RANDOM','random.random()','Synthetic latency simulation.',True)]
 files.append({'id':'payment_gateway','title':'四文件支付网关：跨文件配置溯源',
   'stem':'02_支付网关跨文件配置溯源','files':[gateway,config,auth,utility],
   'instruction':'题目二：审计完整支付网关项目。密码学参数分散在配置、认证、支付调用与对账辅助文件中。请结合定义与使用位置追溯真实取值，完整覆盖上传文件，区分正常校验及仿真用途，交付带原文件和行号的发现。工具顺序由 Agent 自主决定。',
   'expected':exp,'benign_controls':controls,'dynamic_targets':[]})
 for scenario in files:
  scenario['file_count']=len(scenario['files']);scenario['total_lines']=sum(x['lines'] for x in scenario['files'])
  for f in scenario['files']:f.pop('code')
 (OUT/'evidence/scenarios.json').write_text(json.dumps(files,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps([{k:x[k] for k in ['id','file_count','total_lines']} for x in files],ensure_ascii=False))


if __name__=='__main__':main()
