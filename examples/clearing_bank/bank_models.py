"""Typed domain records used by gateway, ledger and reconciliation."""
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum


class PaymentState(str, Enum):
    RECEIVED = "received"
    VALIDATED = "validated"
    POSTED = "posted"
    REJECTED = "rejected"
    REVERSED = "reversed"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Money:
    amount: Decimal
    currency: str

    def as_document(self):
        return {"amount": str(self.amount), "currency": self.currency}

    def add(self, other):
        if self.currency != other.currency:
            raise ValueError("currency mismatch")
        return Money(self.amount + other.amount, self.currency)


@dataclass(frozen=True)
class Account:
    account_id: str
    customer_id: str
    currency: str
    active: bool = True

    def as_document(self):
        return asdict(self)


@dataclass(frozen=True)
class Payment:
    payment_id: str
    debit_account: str
    credit_account: str
    value: Money
    reference: str
    request_id: str

    def as_document(self):
        return {
            "payment_id": self.payment_id,
            "debit_account": self.debit_account,
            "credit_account": self.credit_account,
            "value": self.value.as_document(),
            "reference": self.reference,
            "request_id": self.request_id,
        }


@dataclass(frozen=True)
class JournalEntry:
    entry_id: str
    payment_id: str
    account_id: str
    value: Money
    side: str
    timestamp: str = field(default_factory=utc_now)

    def as_document(self):
        return {
            "entry_id": self.entry_id,
            "payment_id": self.payment_id,
            "account_id": self.account_id,
            "amount": str(self.value.amount),
            "currency": self.value.currency,
            "side": self.side,
            "timestamp": self.timestamp,
        }


@dataclass
class PaymentResult:
    payment_id: str
    state: PaymentState
    fee: Money
    reason: str = ""
    journal_ids: list = field(default_factory=list)

    def as_document(self):
        return {
            "payment_id": self.payment_id,
            "state": self.state.value,
            "fee": self.fee.as_document(),
            "reason": self.reason,
            "journal_ids": list(self.journal_ids),
        }


@dataclass(frozen=True)
class BatchReport:
    batch_id: str
    total: int
    posted: int
    rejected: int
    totals: dict
    created_at: str = field(default_factory=utc_now)

    def as_document(self):
        return asdict(self)
