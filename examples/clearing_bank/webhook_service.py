"""Signed settlement callback handling, freshness checks and replay prevention."""
import hashlib
import hmac
import json
import time


def canonical_callback(document):
    return json.dumps(document, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def signed_bytes(body, timestamp):
    return str(int(timestamp)).encode("ascii") + b"." + body


def sign_callback(body, timestamp, signing_key):
    return hmac.new(signing_key, signed_bytes(body, timestamp),
                    hashlib.sha256).hexdigest()


def verify_callback(body, timestamp, supplied_signature, signing_key):
    expected = sign_callback(body, timestamp, signing_key)
    return hmac.compare_digest(expected, supplied_signature)


def check_timestamp(timestamp, now=None, tolerance=300):
    now = time.time() if now is None else now
    try:
        timestamp = int(timestamp)
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid callback timestamp") from exc
    if abs(now - timestamp) > tolerance:
        raise ValueError("callback outside freshness window")
    return timestamp


def callback_document(body):
    if len(body) > 65536:
        raise ValueError("callback too large")
    document = json.loads(body.decode("utf-8"))
    if not isinstance(document, dict):
        raise ValueError("callback must be object")
    required = {"event_id", "payment_id", "state"}
    if not required.issubset(document):
        raise ValueError("missing callback fields")
    if document["state"] not in ("accepted", "settled", "rejected"):
        raise ValueError("unsupported callback state")
    return document


class CallbackInbox:
    def __init__(self, signing_key):
        self.signing_key = signing_key
        self.accepted_events = {}
        self.payment_states = {}

    def accept(self, body, timestamp, signature, now=None):
        timestamp = check_timestamp(timestamp, now)
        if not verify_callback(body, timestamp, signature, self.signing_key):
            raise ValueError("invalid callback signature")
        document = callback_document(body)
        event_id = document["event_id"]
        if event_id in self.accepted_events:
            previous = self.accepted_events[event_id]
            if previous != document:
                raise ValueError("event identifier reused")
            return {"accepted": True, "duplicate": True, "event_id": event_id}
        self.accepted_events[event_id] = document
        self.payment_states[document["payment_id"]] = document["state"]
        return {"accepted": True, "duplicate": False, "event_id": event_id}

    def state_for(self, payment_id):
        return self.payment_states.get(payment_id)

    def metrics(self):
        counts = {}
        for state in self.payment_states.values():
            counts[state] = counts.get(state, 0) + 1
        return {"event_count": len(self.accepted_events), "states": counts}

    def export_events(self):
        return [dict(self.accepted_events[key]) for key in sorted(self.accepted_events)]
