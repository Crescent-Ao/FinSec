"""Validate payment inputs without accepting implicit numeric coercions."""
from decimal import Decimal, InvalidOperation
import re

from bank_models import Money, Payment
from bank_settings import (MAX_BATCH_ITEMS, MAX_PAYMENT_AMOUNT,
                           MONEY_QUANTUM, SUPPORTED_CURRENCIES)


IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$")


def identifier(value, field):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError("invalid " + field)
    return value


def currency_code(value):
    if value not in SUPPORTED_CURRENCIES:
        raise ValueError("unsupported currency")
    return value


def payment_amount(value):
    if isinstance(value, bool):
        raise ValueError("boolean amount not accepted")
    try:
        amount = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("invalid amount") from exc
    if not amount.is_finite() or amount <= 0 or amount > MAX_PAYMENT_AMOUNT:
        raise ValueError("amount outside range")
    rounded = amount.quantize(MONEY_QUANTUM)
    if rounded != amount:
        raise ValueError("amount has sub-cent precision")
    return rounded


def payment_reference(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("reference required")
    value = value.strip()
    if len(value) > 64 or any(ord(char) < 32 for char in value):
        raise ValueError("invalid reference")
    return value


def parse_payment(row, request_id):
    if not isinstance(row, dict):
        raise ValueError("payment must be an object")
    payment = Payment(
        payment_id=identifier(row.get("payment_id"), "payment_id"),
        debit_account=identifier(row.get("debit_account"), "debit_account"),
        credit_account=identifier(row.get("credit_account"), "credit_account"),
        value=Money(payment_amount(row.get("amount")),
                    currency_code(row.get("currency", "CNY"))),
        reference=payment_reference(row.get("reference")),
        request_id=identifier(request_id, "request_id"),
    )
    if payment.debit_account == payment.credit_account:
        raise ValueError("debit and credit must differ")
    return payment


def parse_batch(rows, request_id):
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_BATCH_ITEMS:
        raise ValueError("invalid batch size")
    payments = []
    seen = set()
    for row in rows:
        payment = parse_payment(row, request_id)
        if payment.payment_id in seen:
            raise ValueError("duplicate payment in batch")
        seen.add(payment.payment_id)
        payments.append(payment)
    return payments


def validate_pagination(offset, limit):
    if type(offset) is not int or type(limit) is not int:
        raise ValueError("integer pagination required")
    if offset < 0 or not 1 <= limit <= 100:
        raise ValueError("pagination outside range")
    return offset, limit


def require_fields(document, names):
    if not isinstance(document, dict):
        raise ValueError("object required")
    missing = [name for name in names if name not in document]
    if missing:
        raise ValueError("missing fields: " + ", ".join(missing))
    return document
