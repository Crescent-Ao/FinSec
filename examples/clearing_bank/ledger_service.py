"""Double-entry posting, reversible results and atomic batch execution."""
from decimal import Decimal
import secrets

from bank_models import JournalEntry, Money, PaymentResult, PaymentState
from bank_settings import fee_for


class LedgerService:
    def __init__(self, repository):
        self.repository = repository

    def _validate_accounts(self, payment):
        debit = self.repository.get_account(payment.debit_account)
        credit = self.repository.get_account(payment.credit_account)
        if not debit.active or not credit.active:
            raise ValueError("inactive account")
        if debit.currency != payment.value.currency:
            raise ValueError("debit currency mismatch")
        if credit.currency != payment.value.currency:
            raise ValueError("credit currency mismatch")

    def _entries(self, payment):
        suffix = secrets.token_hex(8)
        return [
            JournalEntry("D-" + suffix, payment.payment_id,
                         payment.debit_account, payment.value, "debit"),
            JournalEntry("C-" + suffix, payment.payment_id,
                         payment.credit_account, payment.value, "credit"),
        ]

    def post_payment(self, payment):
        previous = self.repository.payment_result(payment.payment_id)
        if previous is not None:
            return previous
        self._validate_accounts(payment)
        amount = payment.value.amount
        self.repository.adjust_balance(payment.debit_account, -amount)
        self.repository.adjust_balance(payment.credit_account, amount)
        entries = self._entries(payment)
        for entry in entries:
            self.repository.append_journal(entry)
        result = PaymentResult(
            payment.payment_id, PaymentState.POSTED,
            Money(fee_for(payment.value.currency, amount), payment.value.currency),
            journal_ids=[entry.entry_id for entry in entries],
        )
        self.repository.save_result(result)
        self.repository.enqueue({"type": "payment.posted", **result.as_document()})
        return result

    def post_batch(self, payments):
        request_ids = {payment.request_id for payment in payments}
        if len(request_ids) != 1:
            raise ValueError("batch must share one request id")
        request_id = next(iter(request_ids))
        self.repository.begin()
        try:
            self.repository.bind_request(request_id, [p.payment_id for p in payments])
            results = [self.post_payment(payment) for payment in payments]
            self.assert_balanced()
            self.repository.commit()
            return results
        except Exception:
            self.repository.rollback()
            raise

    def assert_balanced(self):
        totals = {}
        for entry in self.repository.journal:
            totals.setdefault(entry.value.currency, Decimal("0.00"))
            sign = -1 if entry.side == "debit" else 1
            totals[entry.value.currency] += entry.value.amount * sign
        if any(value != 0 for value in totals.values()):
            raise RuntimeError("unbalanced journal")
        return totals

    def reverse(self, payment):
        existing = self.repository.payment_result(payment.payment_id)
        if existing is None or existing.state != PaymentState.POSTED:
            raise ValueError("posted payment required")
        self.repository.begin()
        try:
            self.repository.adjust_balance(payment.credit_account, -payment.value.amount)
            self.repository.adjust_balance(payment.debit_account, payment.value.amount)
            existing.state = PaymentState.REVERSED
            existing.reason = "reversed by authorised operator"
            self.repository.enqueue({"type": "payment.reversed", **existing.as_document()})
            self.repository.commit()
            return existing
        except Exception:
            self.repository.rollback()
            raise

    def account_statement(self, account_id):
        account = self.repository.get_account(account_id)
        return {"account": account.as_document(),
                "balance": str(self.repository.balance(account_id)),
                "entries": [entry.as_document() for entry in self.repository.entries_for(account_id)]}
