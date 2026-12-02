"""Settlement payload encryption and authenticated envelope helpers."""
import base64
import json
import secrets
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad, unpad

from bank_settings import PAYMENT_MASTER_KEY, PAYMENT_FIXED_IV


def encode_document(document):
    return json.dumps(document, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def decode_document(payload):
    if not isinstance(payload, bytes):
        raise ValueError("bytes required")
    document = json.loads(payload.decode("utf-8"))
    if not isinstance(document, dict):
        raise ValueError("object required")
    return document


def encrypt_settlement(payload):
    """Encrypt the daily settlement message using the shared configuration."""
    cipher = AES.new(PAYMENT_MASTER_KEY, AES.MODE_CBC, iv=PAYMENT_FIXED_IV)
    return cipher.encrypt(pad(payload, AES.block_size))


def decrypt_settlement(ciphertext):
    cipher = AES.new(PAYMENT_MASTER_KEY, AES.MODE_CBC, iv=PAYMENT_FIXED_IV)
    return unpad(cipher.decrypt(ciphertext), AES.block_size)


def encrypt_authenticated(payload, key, associated_data=b""):
    nonce = secrets.token_bytes(12)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    cipher.update(associated_data)
    ciphertext, tag = cipher.encrypt_and_digest(payload)
    return {"nonce": nonce, "ciphertext": ciphertext, "tag": tag}


def decrypt_authenticated(envelope, key, associated_data=b""):
    nonce = envelope["nonce"]
    if not isinstance(nonce, bytes) or len(nonce) != 12:
        raise ValueError("invalid nonce")
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce)
    cipher.update(associated_data)
    return cipher.decrypt_and_verify(envelope["ciphertext"], envelope["tag"])


def encode_envelope(envelope):
    return {name: base64.b64encode(value).decode("ascii")
            for name, value in envelope.items()}


def decode_envelope(document):
    required = {"nonce", "ciphertext", "tag"}
    if set(document) != required:
        raise ValueError("invalid envelope fields")
    try:
        return {name: base64.b64decode(document[name], validate=True)
                for name in sorted(required)}
    except Exception as exc:
        raise ValueError("invalid encoded envelope") from exc


def seal_report(document, key, report_id):
    payload = encode_document(document)
    associated_data = report_id.encode("utf-8")
    return encode_envelope(encrypt_authenticated(payload, key, associated_data))


def open_report(document, key, report_id):
    envelope = decode_envelope(document)
    associated_data = report_id.encode("utf-8")
    return decode_document(decrypt_authenticated(envelope, key, associated_data))


def envelope_metadata(document):
    return {"fields": sorted(document),
            "encoded_ciphertext_bytes": len(document.get("ciphertext", "")),
            "authenticated": "tag" in document}
