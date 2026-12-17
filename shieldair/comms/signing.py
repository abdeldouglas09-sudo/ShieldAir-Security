"""HMAC-SHA256 signatures for webhooks and other machine-to-machine messages.

Signature = HMAC(secret, f"{timestamp}.{body}"), sent as
`X-ShieldAir-Timestamp` and `X-ShieldAir-Signature: v1=<hex>`. Receivers
reject stale timestamps (replay protection) and compare in constant time.
"""

from __future__ import annotations

import hashlib
import hmac
import time

MIN_SECRET_BYTES = 32


class SignatureError(ValueError):
    pass


def _check_secret(secret: bytes) -> None:
    if len(secret) < MIN_SECRET_BYTES:
        raise SignatureError(f"signing secret must be at least {MIN_SECRET_BYTES} bytes")


def sign(secret: bytes, body: bytes, timestamp: int | None = None) -> dict[str, str]:
    _check_secret(secret)
    ts = int(time.time() if timestamp is None else timestamp)
    mac = hmac.new(secret, f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    return {"X-ShieldAir-Timestamp": str(ts), "X-ShieldAir-Signature": f"v1={mac}"}


def verify(secret: bytes, body: bytes, headers: dict[str, str], *, max_age_s: int = 300,
           now: float | None = None) -> None:
    """Raise SignatureError unless the headers carry a valid, fresh signature."""
    _check_secret(secret)
    try:
        ts = int(headers["X-ShieldAir-Timestamp"])
        given = headers["X-ShieldAir-Signature"]
    except (KeyError, ValueError) as exc:
        raise SignatureError("missing or malformed signature headers") from exc
    if abs((time.time() if now is None else now) - ts) > max_age_s:
        raise SignatureError("signature timestamp outside the allowed window")
    expected = sign(secret, body, ts)["X-ShieldAir-Signature"]
    if not hmac.compare_digest(expected, given):
        raise SignatureError("bad signature")
