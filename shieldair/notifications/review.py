"""Operator review of review_required alerts (possible weapon): the human in the loop.

A detector never dispatches anyone on its own. A `possible_weapon` alert waits
in the router with review "pending" until an operator looks at its evidence
and confirms or rejects it here. Only a confirm sends it to
`notifications.dispatch_channels`.

    ReviewServer   small HTTP endpoint inside the process that owns the router
                   (`shieldair detect --alerts`), on 127.0.0.1 by default:

                     GET  /alerts/pending          pending alerts (JSON)
                     POST /alerts/<id>/review      {"decision": "confirm" | "reject",
                                                    "by": "<operator id>", "reason": "..."}

                   Every request is HMAC-signed exactly like ShieldAir's
                   webhooks (X-ShieldAir-Timestamp / X-ShieldAir-Signature over
                   the body, 5-minute window); anything unsigned gets 401.
    send_review    client used by `shieldair review` (signs and posts).
    ReviewAudit    append-only JSON lines: wall-clock UTC time, operator,
                   decision, reason, result, client address. Refused requests
                   (bad signature, unknown alert, already reviewed) are logged too.

A replayed request inside the window is harmless: a review applies only while
the alert is still pending, so a second confirm changes nothing (409).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..comms.signing import SignatureError, sign, verify
from .router import AlertRouter

log = logging.getLogger(__name__)

DECISIONS = ("confirm", "reject")
DEFAULT_LISTEN = "127.0.0.1:8766"
_REVIEW_PATH = re.compile(r"^/alerts/([A-Za-z0-9._:-]+)/review$")
MAX_BODY = 16_384


class ReviewError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class ReviewAudit:
    """Append-only JSON-lines audit trail of review requests."""

    def __init__(self, path: str | None):
        self.path = path
        self._lock = threading.Lock()
        self.entries: list[dict] = []

    def write(self, **entry) -> dict:
        entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **entry}
        with self._lock:
            self.entries.append(entry)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, separators=(",", ":")) + "\n")
        return entry


def apply_review(router: AlertRouter, alert_id: str, decision: str, by: str, reason: str) -> dict:
    """Confirm or reject one pending alert. Raises ReviewError (HTTP status + message)."""
    if decision not in DECISIONS:
        raise ReviewError(400, f"decision must be one of {DECISIONS}")
    by, reason = (by or "").strip(), (reason or "").strip()
    if not by:
        raise ReviewError(400, "'by' (operator id) is required")
    if not reason:
        raise ReviewError(400, "'reason' is required (it goes in the audit log)")
    with router.lock:
        alert = router.alerts.get(alert_id)
        if alert is None:
            raise ReviewError(404, f"no alert {alert_id}")
        if alert.review != "pending":
            raise ReviewError(409, f"alert {alert_id} is not pending review (review={alert.review})")
        if decision == "confirm":
            router.confirm(alert_id, by, router.last_now, reason=reason)
        else:
            router.reject(alert_id, by, router.last_now, reason=reason)
        return alert.to_payload()


class ReviewServer:
    def __init__(self, router: AlertRouter, secret: bytes, *, listen: str = DEFAULT_LISTEN,
                 audit: ReviewAudit | None = None):
        verify(secret, b"", sign(secret, b""))           # rejects short secrets up front
        host, _, port = listen.rpartition(":")
        self.router, self.secret = router, secret
        self.audit = audit or ReviewAudit(None)
        self._httpd = ThreadingHTTPServer((host or "127.0.0.1", int(port)), self._handler())
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "ReviewServer":
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="review-server", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, status: int, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _signed_body(self) -> bytes | None:
                n = int(self.headers.get("Content-Length") or 0)
                if n > MAX_BODY:
                    self._reply(413, {"error": "body too large"})
                    return None
                body = self.rfile.read(n) if n else b""
                try:
                    verify(server.secret, body, {k: self.headers.get(k, "") for k in
                                                 ("X-ShieldAir-Timestamp", "X-ShieldAir-Signature")})
                except SignatureError as exc:
                    server.audit.write(result="refused", status=401, path=self.path, error=str(exc),
                                       client=self.client_address[0])
                    self._reply(401, {"error": str(exc)})
                    return None
                return body

            def do_GET(self):  # noqa: N802 (http.server naming)
                if self.path != "/alerts/pending":
                    self._reply(404, {"error": "not found"})
                    return
                if self._signed_body() is None:
                    return
                with server.router.lock:
                    pending = [a.to_payload() for a in server.router.alerts.values() if a.review == "pending"]
                self._reply(200, {"pending": pending})

            def do_POST(self):  # noqa: N802
                m = _REVIEW_PATH.match(self.path)
                if not m:
                    self._reply(404, {"error": "not found"})
                    return
                body = self._signed_body()
                if body is None:
                    return
                alert_id = m.group(1)
                try:
                    req = json.loads(body or b"{}")
                    if not isinstance(req, dict):
                        raise ValueError
                except ValueError:
                    req = None
                decision = by = reason = None
                try:
                    if req is None:
                        raise ReviewError(400, "body must be a JSON object")
                    decision, by, reason = req.get("decision"), req.get("by"), req.get("reason")
                    alert = apply_review(server.router, alert_id, str(decision), str(by or ""), str(reason or ""))
                except ReviewError as exc:
                    server.audit.write(result="refused", status=exc.status, alert_id=alert_id, decision=decision,
                                       by=by, reason=reason, error=str(exc), client=self.client_address[0])
                    self._reply(exc.status, {"error": str(exc)})
                    return
                server.audit.write(result=alert["review"], status=200, alert_id=alert_id, decision=decision,
                                   by=alert["reviewed_by"], reason=alert["review_reason"], kind=alert["kind"],
                                   zone=alert["zone"], client=self.client_address[0])
                log.warning("alert %s %s by %s: %s", alert_id, alert["review"], alert["reviewed_by"],
                            alert["review_reason"])
                self._reply(200, {"alert": alert})

            def log_message(self, *args):
                pass

        return Handler


def _request(method: str, url: str, secret: bytes, body: bytes, timeout: float) -> tuple[int, dict]:
    req = urllib.request.Request(url, data=body if method == "POST" else None, method=method,
                                 headers={"Content-Type": "application/json", **sign(secret, body)})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # local endpoint: never via a proxy
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read() or b"{}")
        except ValueError:
            return exc.code, {"error": exc.reason}


def send_review(base_url: str, secret: bytes, alert_id: str, decision: str, by: str, reason: str,
                timeout: float = 5.0) -> tuple[int, dict]:
    body = json.dumps({"decision": decision, "by": by, "reason": reason, "sent_at": time.time()}).encode()
    return _request("POST", f"{base_url.rstrip('/')}/alerts/{alert_id}/review", secret, body, timeout)


def list_pending(base_url: str, secret: bytes, timeout: float = 5.0) -> tuple[int, dict]:
    return _request("GET", f"{base_url.rstrip('/')}/alerts/pending", secret, b"", timeout)
