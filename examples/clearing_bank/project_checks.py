"""Executable offline functional checks for the clearing-bank sample.

Run with the repository Python environment. These checks establish that the
business project is coherent; audit reference annotations are stored elsewhere.
"""
from decimal import Decimal
import json
import secrets

from account_auth import CustomerDirectory, LoginAttempts
from bank_settings import FeePolicy
from export_archive import ArchiveStore, export_summary
from input_validation import parse_batch, payment_amount
from payment_crypto import (decode_envelope, decrypt_authenticated,
                            decrypt_settlement, encrypt_authenticated,
                            encrypt_settlement, open_report, seal_report)
from settlement_gateway import SettlementGateway
from webhook_service import canonical_callback, sign_callback


def assert_raises(kind, function, *args):
    try:
        function(*args)
    except kind:
        return
    raise AssertionError("expected " + kind.__name__)


def sample_rows():
    return [{"payment_id": "PAY-001", "debit_account": "ACC-001",
             "credit_account": "ACC-002", "amount": "10.00",
             "currency": "CNY", "reference": "demo settlement"}]


def gateway_fixture():
    gateway = SettlementGateway(secrets.token_bytes(32))
    gateway.register_customer("CUS-001", "ExamplePassword-001")
    gateway.register_customer("CUS-002", "ExamplePassword-002")
    gateway.open_account("CUS-001", "ACC-001", opening="100.00")
    gateway.open_account("CUS-002", "ACC-002", opening="0.00")
    return gateway


def check_validation():
    assert payment_amount("1.20") == Decimal("1.20")
    for value in [True, "NaN", "-1.00", "1.001", "0.00"]:
        assert_raises(ValueError, payment_amount, value)
    assert len(parse_batch(sample_rows(), "REQ-001")) == 1
    assert_raises(ValueError, parse_batch, sample_rows() * 2, "REQ-001")


def check_authentication():
    directory = CustomerDirectory()
    directory.register("customer", "ExamplePassword-001")
    assert directory.authenticate("customer", "ExamplePassword-001")["ok"]
    assert not directory.authenticate("customer", "IncorrectPassword")["ok"]
    limiter = LoginAttempts(maximum=2, window_seconds=10)
    limiter.record_failure("c", now=10)
    limiter.record_failure("c", now=11)
    assert not limiter.can_attempt("c", now=12)
    assert limiter.can_attempt("c", now=30)


def check_posting_and_idempotency():
    gateway = gateway_fixture()
    first = gateway.submit("CUS-001", "ExamplePassword-001", sample_rows(), "REQ-001")
    second = gateway.submit("CUS-001", "ExamplePassword-001", sample_rows(), "REQ-001")
    assert first == second
    assert gateway.repository.balance("ACC-001") == Decimal("90.00")
    assert gateway.repository.balance("ACC-002") == Decimal("10.00")
    assert len(gateway.repository.journal) == 2
    assert gateway.ledger.assert_balanced()["CNY"] == 0
    assert len(gateway.drain_events()) == 1
    assert gateway.drain_events() == []


def check_atomic_rollback():
    gateway = gateway_fixture()
    rows = sample_rows()
    rows.append({**rows[0], "payment_id": "PAY-002", "amount": "200.00"})
    assert_raises(ValueError, gateway.submit, "CUS-001", "ExamplePassword-001",
                  rows, "REQ-ROLLBACK")
    assert gateway.repository.balance("ACC-001") == Decimal("100.00")
    assert gateway.repository.balance("ACC-002") == Decimal("0.00")
    assert gateway.repository.journal == []


def check_cipher_interfaces():
    payload = b"example settlement document"
    assert decrypt_settlement(encrypt_settlement(payload)) == payload
    key = secrets.token_bytes(16)
    envelope = encrypt_authenticated(payload, key, b"report-001")
    assert decrypt_authenticated(envelope, key, b"report-001") == payload
    modified = {**envelope, "tag": bytes(len(envelope["tag"]))}
    assert_raises(ValueError, decrypt_authenticated, modified, key, b"report-001")
    document = {"report_id": "R-001", "count": 3}
    sealed = seal_report(document, key, "R-001")
    assert open_report(sealed, key, "R-001") == document


def check_reconciliation_and_archive():
    gateway = gateway_fixture()
    gateway.submit("CUS-001", "ExamplePassword-001", sample_rows(), "REQ-001")
    report = gateway.reconcile("BATCH-001", [{"payment_id": "PAY-001",
                                            "amount": "10.00", "currency": "CNY"}])
    assert report["comparison"]["matched"] == ["PAY-001"]
    assert not gateway.reconciliation.has_discrepancies("BATCH-001")
    summary = gateway.archive_report("EXPORT-001")
    assert summary["totals"] == {"CNY": "10.00"}
    assert gateway.archives.read_ciphertext("EXPORT-001")


def check_signed_callbacks():
    gateway = gateway_fixture()
    document = {"event_id": "EVT-001", "payment_id": "PAY-001", "state": "settled"}
    body = canonical_callback(document)
    signature = sign_callback(body, 100, gateway.callbacks.signing_key)
    assert not gateway.receive_callback(body, 100, signature, now=100)["duplicate"]
    assert gateway.receive_callback(body, 100, signature, now=100)["duplicate"]
    assert_raises(ValueError, gateway.receive_callback, body, 100, "0" * 64, 100)
    assert_raises(ValueError, gateway.receive_callback, body, 100, signature, 1000)
    assert gateway.callbacks.state_for("PAY-001") == "settled"


def check_fee_policy():
    fee = FeePolicy("CNY", Decimal("0.10"), Decimal("0.01"),
                    Decimal("0.10"), Decimal("10.00"))
    assert fee.calculate(Decimal("100.00")) == Decimal("1.10")
    assert fee.calculate(Decimal("100000.00")) == Decimal("10.00")


def main():
    checks = [check_validation, check_authentication, check_posting_and_idempotency,
              check_atomic_rollback, check_cipher_interfaces,
              check_reconciliation_and_archive, check_signed_callbacks,
              check_fee_policy]
    passed = []
    for check in checks:
        check()
        passed.append(check.__name__)
    print(json.dumps({"checks_passed": passed, "total": len(passed)}))


if __name__ == "__main__":
    main()
