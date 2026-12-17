"""Secure messaging primitives shared by alerts and video streaming.

    signing.py       HMAC-SHA256 message signatures with timestamp + replay window
    stream_auth.py   short-lived, scoped tokens for live video stream access
"""

from .signing import SignatureError, sign, verify
from .stream_auth import StreamTokenIssuer, TokenError

__all__ = ["SignatureError", "StreamTokenIssuer", "TokenError", "sign", "verify"]
