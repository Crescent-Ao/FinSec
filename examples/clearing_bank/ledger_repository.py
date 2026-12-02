"""In-memory repository with explicit transaction snapshots for local tests."""
from copy import deepcopy
from decimal import Decimal

from bank_models import Account


class LedgerRepository:
    def __init__(self):
        self.accounts = {}
        self.balances = {}
        self.journal = []
        self.results = {}
        self.requests = {}
        self.outbox = []
        self._snapshot = None

    def create_account(self, account_id, customer_id, currency, opening="0.00"):
        if account_id in self.accounts:
            raise ValueError("account already exists")
        balance = Decimal(str(opening))
        if not balance.is_finite() or balance < 0:
            raise ValueError("invalid opening balance")
        account = Account(account_id, customer_id, currency)
        self.accounts[account_id] = account
        self.balances[account_id] = balance
        return account

    def get_account(self, account_id):
        try:
            return self.accounts[account_id]
        except KeyError as exc:
            raise ValueError("unknown account") from exc

    def balance(self, account_id):
        self.get_account(account_id)
        return self.balances[account_id]

    def begin(self):
        if self._snapshot is not None:
            raise RuntimeError("nested transaction not supported")
        self._snapshot = deepcopy({
            "balances": self.balances,
            "journal": self.journal,
            "results": self.results,
            "requests": self.requests,
            "outbox": self.outbox,
        })

    def commit(self):
        if self._snapshot is None:
            raise RuntimeError("no transaction")
        self._snapshot = None

    def rollback(self):
        if self._snapshot is None:
            raise RuntimeError("no transaction")
        for name, value in self._snapshot.items():
            setattr(self, name, value)
        self._snapshot = None

    def adjust_balance(self, account_id, delta):
        self.get_account(account_id)
        updated = self.balances[account_id] + delta
        if updated < 0:
            raise ValueError("insufficient balance")
        self.balances[account_id] = updated

    def append_journal(self, entry):
        if any(item.entry_id == entry.entry_id for item in self.journal):
            raise ValueError("duplicate journal entry")
        self.journal.append(entry)

    def save_result(self, result):
        self.results[result.payment_id] = result

    def payment_result(self, payment_id):
        return self.results.get(payment_id)

    def bind_request(self, request_id, payment_ids):
        values = list(payment_ids)
        existing = self.requests.get(request_id)
        if existing is not None and existing != values:
            raise ValueError("request reused with different payments")
        self.requests[request_id] = values

    def enqueue(self, event):
        self.outbox.append(deepcopy(event))

    def drain_outbox(self):
        items = deepcopy(self.outbox)
        self.outbox.clear()
        return items

    def entries_for(self, account_id):
        return [entry for entry in self.journal if entry.account_id == account_id]

    def snapshot_document(self):
        return {
            "accounts": [item.as_document() for item in self.accounts.values()],
            "balances": {key: str(value) for key, value in self.balances.items()},
            "journal": [item.as_document() for item in self.journal],
            "results": [item.as_document() for item in self.results.values()],
            "pending_events": len(self.outbox),
        }
