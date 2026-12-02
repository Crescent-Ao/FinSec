"""Match external settlement rows to journal records and build discrepancy reports."""
from collections import defaultdict
from decimal import Decimal, InvalidOperation

from bank_models import BatchReport


def normalise_external(rows):
    result = []
    for row in rows:
        try:
            amount = Decimal(str(row["amount"]))
        except (KeyError, InvalidOperation) as exc:
            raise ValueError("invalid reconciliation amount") from exc
        if not amount.is_finite():
            raise ValueError("nonfinite amount")
        result.append({"payment_id": str(row["payment_id"]),
                       "amount": amount.quantize(Decimal("0.01")),
                       "currency": str(row.get("currency", "CNY"))})
    return result


def external_index(rows):
    indexed = {}
    for row in normalise_external(rows):
        if row["payment_id"] in indexed:
            raise ValueError("duplicate external reference")
        indexed[row["payment_id"]] = row
    return indexed


def journal_credit_index(entries):
    indexed = {}
    for entry in entries:
        if entry.side != "credit":
            continue
        indexed[entry.payment_id] = {
            "payment_id": entry.payment_id,
            "amount": entry.value.amount,
            "currency": entry.value.currency,
        }
    return indexed


def compare_indexes(internal, external):
    matched, missing, extra, mismatched = [], [], [], []
    for payment_id in sorted(set(internal) | set(external)):
        left, right = internal.get(payment_id), external.get(payment_id)
        if left is None:
            extra.append(payment_id)
        elif right is None:
            missing.append(payment_id)
        elif left["amount"] != right["amount"] or left["currency"] != right["currency"]:
            mismatched.append({"payment_id": payment_id,
                               "internal": str(left["amount"]),
                               "external": str(right["amount"])})
        else:
            matched.append(payment_id)
    return {"matched": matched, "missing": missing,
            "extra": extra, "mismatched": mismatched}


def totals_by_currency(rows):
    totals = defaultdict(lambda: Decimal("0.00"))
    for row in rows:
        totals[row["currency"]] += row["amount"]
    return {currency: str(amount.quantize(Decimal("0.01")))
            for currency, amount in sorted(totals.items())}


class ReconciliationService:
    def __init__(self, repository):
        self.repository = repository
        self.reports = {}

    def reconcile(self, batch_id, external_rows):
        if batch_id in self.reports:
            raise ValueError("batch already reconciled")
        internal = journal_credit_index(self.repository.journal)
        external = external_index(external_rows)
        comparison = compare_indexes(internal, external)
        report = BatchReport(batch_id, len(external), len(comparison["matched"]),
                             len(comparison["mismatched"]),
                             totals_by_currency(external.values()))
        document = {"report": report.as_document(), "comparison": comparison}
        self.reports[batch_id] = document
        return document

    def has_discrepancies(self, batch_id):
        comparison = self.reports[batch_id]["comparison"]
        return any(comparison[name] for name in ("missing", "extra", "mismatched"))

    def export_rows(self):
        rows = []
        for entry in self.repository.journal:
            if entry.side == "credit":
                rows.append({"account_id": entry.account_id,
                             "reference": entry.payment_id,
                             "amount": str(entry.value.amount),
                             "currency": entry.value.currency})
        return rows
