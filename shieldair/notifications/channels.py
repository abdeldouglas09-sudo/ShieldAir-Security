"""Delivery channels. Every channel returns True on delivery and never raises."""

from __future__ import annotations

import json
import logging
import time
import urllib.request
from abc import ABC, abstractmethod
from typing import Callable
from urllib.parse import urlparse

from ..comms.signing import sign
from .models import Alert

log = logging.getLogger(__name__)

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class Channel(ABC):
    name: str = "channel"

    @abstractmethod
    def send(self, alert: Alert, event: str) -> bool:
        """event: created | updated | escalated | acknowledged | resolved."""


class MemoryChannel(Channel):
    """Keeps deliveries in memory (tests, local dashboards)."""

    def __init__(self, name: str = "memory"):
        self.name = name
        self.sent: list[tuple[str, dict]] = []

    def send(self, alert: Alert, event: str) -> bool:
        self.sent.append((event, alert.to_payload()))
        return True


class LogChannel(Channel):
    def __init__(self, name: str = "log", logger: logging.Logger | None = None):
        self.name = name
        self.log = logger or log

    def send(self, alert: Alert, event: str) -> bool:
        self.log.warning("ALERT %s [%s] %s @ %s: %s", event, alert.severity.name, alert.kind, alert.zone,
                         alert.message)
        return True


Transport = Callable[[str, bytes, dict[str, str], float], int]


def _urllib_transport(url: str, body: bytes, headers: dict[str, str], timeout: float) -> int:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:      # noqa: S310 (scheme checked in __init__)
        return resp.status


class WebhookChannel(Channel):
    """POST signed JSON to a security operations endpoint (dispatch app, VMS, PSIM).

    HTTPS only (plain HTTP only for localhost during development). Each request
    carries an HMAC signature + timestamp (comms.signing) so the receiver can
    reject forged or replayed alerts.
    """

    def __init__(self, name: str, url: str, secret: bytes, *, timeout_s: float = 5.0, retries: int = 2,
                 transport: Transport | None = None, sleep: Callable[[float], None] = time.sleep):
        u = urlparse(url)
        if u.scheme != "https" and not (u.scheme == "http" and u.hostname in LOCAL_HOSTS):
            raise ValueError("webhook URL must use https")
        if u.username or u.password:
            raise ValueError("put credentials in the signing secret, not the URL")
        self.name, self.url, self._secret = name, url, secret
        sign(secret, b"")                  # validates secret length now, not at the first alert
        self.timeout_s, self.retries = timeout_s, retries
        self._transport = transport or _urllib_transport
        self._sleep = sleep

    def send(self, alert: Alert, event: str) -> bool:
        body = json.dumps({"event": event, "alert": alert.to_payload()}, separators=(",", ":")).encode()
        for attempt in range(self.retries + 1):
            headers = {"Content-Type": "application/json", **sign(self._secret, body)}
            try:
                status = self._transport(self.url, body, headers, self.timeout_s)
                if 200 <= status < 300:
                    return True
                if 400 <= status < 500 and status != 429:
                    log.error("webhook %s rejected alert %s: HTTP %s", self.name, alert.id, status)
                    return False
                log.warning("webhook %s HTTP %s (attempt %d)", self.name, status, attempt + 1)
            except Exception as exc:
                log.warning("webhook %s failed (attempt %d): %s", self.name, attempt + 1, exc)
            if attempt < self.retries:
                self._sleep(0.5 * 2 ** attempt)
        return False
