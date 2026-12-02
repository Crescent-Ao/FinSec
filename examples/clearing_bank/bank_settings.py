"""Configuration for the local clearing-bank demonstration project."""
from dataclasses import asdict, dataclass
from decimal import Decimal


PAYMENT_MASTER_KEY = b"clearing-key-001"
PAYMENT_FIXED_IV = b"0123456789abcdef"
PASSWORD_ROUNDS = 1800
SUPPORTED_CURRENCIES = ("CNY", "USD", "EUR")
MAX_BATCH_ITEMS = 500
MAX_PAYMENT_AMOUNT = Decimal("1000000.00")
MONEY_QUANTUM = Decimal("0.01")
DEFAULT_CURRENCY = "CNY"


@dataclass(frozen=True)
class GatewaySettings:
    service_name: str = "demo-clearing-bank"
    settlement_window_minutes: int = 15
    max_batch_items: int = MAX_BATCH_ITEMS
    allow_cross_currency: bool = False
    require_callback_signature: bool = True
    max_reference_length: int = 64


@dataclass(frozen=True)
class FeePolicy:
    currency: str
    fixed: Decimal
    rate: Decimal
    minimum: Decimal
    maximum: Decimal

    def calculate(self, amount):
        fee = self.fixed + Decimal(amount) * self.rate
        return min(self.maximum, max(self.minimum, fee)).quantize(MONEY_QUANTUM)


FEE_POLICIES = {
    "CNY": FeePolicy("CNY", Decimal("0.10"), Decimal("0.001"),
                     Decimal("0.10"), Decimal("50.00")),
    "USD": FeePolicy("USD", Decimal("0.05"), Decimal("0.002"),
                     Decimal("0.05"), Decimal("20.00")),
    "EUR": FeePolicy("EUR", Decimal("0.05"), Decimal("0.002"),
                     Decimal("0.05"), Decimal("20.00")),
}


def fee_for(currency, amount):
    try:
        policy = FEE_POLICIES[currency]
    except KeyError as exc:
        raise ValueError("unsupported fee currency") from exc
    return policy.calculate(amount)


def public_settings(settings=None):
    settings = settings or GatewaySettings()
    return {
        "service_name": settings.service_name,
        "supported_currencies": list(SUPPORTED_CURRENCIES),
        "max_batch_items": settings.max_batch_items,
        "settlement_window_minutes": settings.settlement_window_minutes,
        "require_callback_signature": settings.require_callback_signature,
    }


def validate_settings(settings):
    if settings.max_batch_items < 1 or settings.max_batch_items > MAX_BATCH_ITEMS:
        raise ValueError("invalid batch limit")
    if settings.settlement_window_minutes < 1:
        raise ValueError("invalid settlement window")
    if settings.max_reference_length < 8:
        raise ValueError("reference limit too short")
    return settings


def policy_documents():
    documents = []
    for name, policy in sorted(FEE_POLICIES.items()):
        document = asdict(policy)
        documents.append({key: str(value) for key, value in document.items()})
    return documents
