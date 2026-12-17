"""Short-lived, scoped access tokens for live drone video.

A token names one stream (drone + sensor), one viewer and a role, expires
after a few minutes, and is HMAC-signed by the ground station. The media
server (e.g. MediaMTX / an RTSP-over-TLS relay) validates it with
`StreamTokenIssuer.validate` before serving any frame, so a leaked link
stops working quickly and cannot be used for another drone.

Format: base64url(json payload) + "." + base64url(hmac-sha256).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

from .signing import MIN_SECRET_BYTES

ROLES = ("viewer", "supervisor")


class TokenError(ValueError):
    pass


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


class StreamTokenIssuer:
    def __init__(self, secret: bytes, *, ttl_s: int = 300, max_ttl_s: int = 3600):
        if len(secret) < MIN_SECRET_BYTES:
            raise TokenError(f"stream secret must be at least {MIN_SECRET_BYTES} bytes")
        self._secret = secret
        self.ttl_s = ttl_s
        self.max_ttl_s = max_ttl_s
        self._revoked: set[str] = set()

    def _mac(self, payload: bytes) -> bytes:
        return hmac.new(self._secret, payload, hashlib.sha256).digest()

    def issue(self, viewer: str, stream: str, role: str = "viewer", *, ttl_s: int | None = None,
              now: float | None = None) -> str:
        if role not in ROLES:
            raise TokenError(f"unknown role {role!r}")
        ttl = min(ttl_s or self.ttl_s, self.max_ttl_s)
        t = int(time.time() if now is None else now)
        payload = json.dumps({"sub": viewer, "stream": stream, "role": role, "iat": t, "exp": t + ttl,
                              "jti": secrets.token_hex(8)}, separators=(",", ":"), sort_keys=True).encode()
        return f"{_b64(payload)}.{_b64(self._mac(payload))}"

    def validate(self, token: str, stream: str, *, now: float | None = None) -> dict:
        try:
            p64, m64 = token.split(".")
            payload, mac = _unb64(p64), _unb64(m64)
        except (ValueError, TypeError) as exc:
            raise TokenError("malformed token") from exc
        if not hmac.compare_digest(self._mac(payload), mac):
            raise TokenError("bad token signature")
        claims = json.loads(payload)
        if claims["jti"] in self._revoked:
            raise TokenError("token revoked")
        if (time.time() if now is None else now) >= claims["exp"]:
            raise TokenError("token expired")
        if claims["stream"] != stream:
            raise TokenError("token is for another stream")
        return claims

    def revoke(self, token: str) -> None:
        claims = json.loads(_unb64(token.split(".")[0]))
        self._revoked.add(claims["jti"])
