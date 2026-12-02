"""Application facade connecting authentication, validation, ledger and exports."""
import secrets

from account_auth import CustomerDirectory
from bank_settings import GatewaySettings, public_settings, validate_settings
from export_archive import ArchiveStore
from input_validation import parse_batch, validate_pagination
from ledger_repository import LedgerRepository
from ledger_service import LedgerService
from payment_crypto import encode_document, encrypt_settlement
from reconciliation_service import ReconciliationService
from webhook_service import CallbackInbox


class SettlementGateway:
    def __init__(self, callback_key, settings=None):
        self.settings = validate_settings(settings or GatewaySettings())
        self.customers = CustomerDirectory()
        self.repository = LedgerRepository()
        self.ledger = LedgerService(self.repository)
        self.reconciliation = ReconciliationService(self.repository)
        self.archives = ArchiveStore()
        self.callbacks = CallbackInbox(callback_key)
        self.requests = {}

    def register_customer(self, customer_id, password):
        self.customers.register(customer_id, password)
        return {"customer_id": customer_id, "registered": True}

    def open_account(self, customer_id, account_id, currency="CNY", opening="0.00"):
        if customer_id not in self.customers.records:
            raise ValueError("customer not registered")
        return self.repository.create_account(account_id, customer_id,
                                              currency, opening).as_document()

    def _authorise_payments(self, customer_id, payments):
        for payment in payments:
            debit = self.repository.get_account(payment.debit_account)
            if debit.customer_id != customer_id:
                raise ValueError("debit account belongs to another customer")

    def submit(self, customer_id, password, rows, request_id):
        authentication = self.customers.authenticate(customer_id, password)
        if not authentication["ok"]:
            return {"ok": False, "reason": authentication["reason"]}
        payments = parse_batch(rows, request_id)
        self._authorise_payments(customer_id, payments)
        results = self.ledger.post_batch(payments)
        document = {"request_id": request_id,
                    "results": [result.as_document() for result in results]}
        self.requests[request_id] = document
        return {"ok": True, **document}

    def settlement_message(self, request_id):
        document = self.requests[request_id]
        return {"request_id": request_id,
                "encrypted_payload": encrypt_settlement(encode_document(document)).hex()}

    def reconcile(self, batch_id, external_rows):
        return self.reconciliation.reconcile(batch_id, external_rows)

    def archive_report(self, export_id):
        rows = self.reconciliation.export_rows()
        return self.archives.write(export_id, rows)

    def receive_callback(self, body, timestamp, signature, now=None):
        return self.callbacks.accept(body, timestamp, signature, now)

    def list_requests(self, offset=0, limit=20):
        offset, limit = validate_pagination(offset, limit)
        keys = sorted(self.requests)[offset:offset + limit]
        return [dict(self.requests[key]) for key in keys]

    def new_request_id(self):
        return "REQ-" + secrets.token_hex(8)

    def health(self):
        return {"settings": public_settings(self.settings),
                "customers": self.customers.public_summary(),
                "accounts": len(self.repository.accounts),
                "journal_entries": len(self.repository.journal),
                "callbacks": self.callbacks.metrics()}

    def drain_events(self):
        return self.repository.drain_outbox()

    def customer_accounts(self, customer_id):
        return [account.as_document() for account in self.repository.accounts.values()
                if account.customer_id == customer_id]

    def account_statement(self, account_id):
        return self.ledger.account_statement(account_id)
