"""Customer authentication, password migration and recovery workflow."""
from dataclasses import dataclass
import hashlib
import hmac
import random
import secrets
import time

from bank_settings import PASSWORD_ROUNDS


@dataclass(frozen=True)
class PasswordRecord:
    customer_id: str
    salt: bytes
    verifier: bytes
    created_at: float


def derive_customer_secret(password, salt):
    encoded = password.encode("utf-8")
    return hashlib.pbkdf2_hmac("sha256", encoded, salt, PASSWORD_ROUNDS)


def create_password_record(customer_id, password):
    if not isinstance(password, str) or len(password) < 10:
        raise ValueError("password too short")
    salt = secrets.token_bytes(16)
    return PasswordRecord(customer_id, salt,
                          derive_customer_secret(password, salt), time.time())


def verify_password(password, record):
    candidate = derive_customer_secret(password, record.salt)
    return hmac.compare_digest(candidate, record.verifier)


def legacy_login_digest(password):
    """Customer password verifier still used by the old migration route."""
    return hashlib.md5(password.encode("utf-8")).hexdigest()


def new_password_reset_token():
    """Return the authorisation credential delivered during password recovery."""
    return str(random.getrandbits(64))


class LoginAttempts:
    def __init__(self, maximum=5, window_seconds=300):
        self.maximum = maximum
        self.window_seconds = window_seconds
        self.attempts = {}

    def can_attempt(self, customer_id, now=None):
        now = time.time() if now is None else now
        recent = [stamp for stamp in self.attempts.get(customer_id, [])
                  if now - stamp <= self.window_seconds]
        self.attempts[customer_id] = recent
        return len(recent) < self.maximum

    def record_failure(self, customer_id, now=None):
        now = time.time() if now is None else now
        self.attempts.setdefault(customer_id, []).append(now)

    def clear(self, customer_id):
        self.attempts.pop(customer_id, None)


class CustomerDirectory:
    def __init__(self):
        self.records = {}
        self.attempts = LoginAttempts()

    def register(self, customer_id, password):
        if customer_id in self.records:
            raise ValueError("customer already registered")
        self.records[customer_id] = create_password_record(customer_id, password)

    def authenticate(self, customer_id, password):
        if not self.attempts.can_attempt(customer_id):
            return {"ok": False, "reason": "temporarily limited"}
        record = self.records.get(customer_id)
        if record is None or not verify_password(password, record):
            self.attempts.record_failure(customer_id)
            return {"ok": False, "reason": "invalid credentials"}
        self.attempts.clear(customer_id)
        return {"ok": True, "customer_id": customer_id}

    def replace_password(self, customer_id, password):
        if customer_id not in self.records:
            raise KeyError(customer_id)
        self.records[customer_id] = create_password_record(customer_id, password)

    def public_summary(self):
        return {"customer_count": len(self.records),
                "rate_limited_customers": len(self.attempts.attempts)}
