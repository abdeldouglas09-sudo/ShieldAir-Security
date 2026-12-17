import json

import pytest

from shieldair.comms.signing import SignatureError, sign, verify
from shieldair.comms.stream_auth import StreamTokenIssuer, TokenError
from shieldair.notifications.channels import Channel, MemoryChannel, WebhookChannel
from shieldair.notifications.models import AlertStatus
from shieldair.notifications.router import AlertRouter, Route
from shieldair.vision.detection import SecurityEvent, Severity

SECRET = b"s" * 32


def router(**kw):
    ops, sup = MemoryChannel("ops"), MemoryChannel("supervisor")
    r = AlertRouter("site", [ops, sup], [Route(["ops"], Severity.LOW), Route(["supervisor"], Severity.HIGH)],
                    escalation_channels=["supervisor"], **kw)
    return r, ops, sup


def ev(kind="perimeter_intrusion", sev=Severity.HIGH, zone="yard"):
    return SecurityEvent(kind, sev, zone, "intruder", position=(10, 10))


def test_routing_by_severity():
    r, ops, sup = router()
    r.ingest(ev(sev=Severity.LOW, kind="perimeter_approach"), 0)
    r.ingest(ev(), 0)
    assert len(ops.sent) == 2 and len(sup.sent) == 1


def test_dedup_within_cooldown_and_severity_raise():
    r, ops, sup = router(cooldown_s=60)
    a = r.ingest(ev(sev=Severity.MEDIUM), 0)
    b = r.ingest(ev(sev=Severity.MEDIUM), 30)
    assert a is b and a.occurrences == 2 and len(ops.sent) == 1
    r.ingest(ev(sev=Severity.CRITICAL), 40)
    assert a.severity is Severity.CRITICAL and ops.sent[-1][0] == "updated" and len(sup.sent) == 1
    c = r.ingest(ev(sev=Severity.MEDIUM), 200)                  # cooldown passed: new alert
    assert c is not a


def test_escalation_until_acknowledged():
    r, ops, sup = router(escalate_after_s=60, max_escalations=2)
    a = r.ingest(ev(), 0)
    assert r.tick(30) == []
    assert r.tick(61) == [a] and a.escalation_level == 1
    r.acknowledge(a.id, "guard-7", 70)
    assert r.tick(500) == [] and a.status is AlertStatus.ACKNOWLEDGED
    r.resolve(a.id, "guard-7", 80)
    assert r.open_alerts() == []
    assert [e for e, _ in sup.sent] == ["created", "escalated", "acknowledged", "resolved"]


def test_low_severity_never_escalates():
    r, ops, sup = router(escalate_after_s=10)
    r.ingest(ev(sev=Severity.LOW, kind="perimeter_approach"), 0)
    assert r.tick(1000) == []


def test_evidence_must_be_privacy_masked():
    r, *_ = router()
    a = r.ingest(ev(), 0)
    with pytest.raises(ValueError):
        r.attach_evidence(a.id, "s3://raw/frame.jpg", privacy_masked=False)
    r.attach_evidence(a.id, "clip-123", privacy_masked=True)
    assert a.to_payload()["evidence"] == ["clip-123"]


class Flaky(Channel):
    name = "flaky"

    def __init__(self):
        self.calls = 0

    def send(self, alert, event):
        self.calls += 1
        return self.calls > 1


def test_failed_deliveries_are_retried_on_tick():
    f = Flaky()
    r = AlertRouter("site", [f], [Route(["flaky"])])
    r.ingest(ev(), 0)
    r.tick(1)
    assert f.calls == 2 and r._failed == []


def test_unknown_channel_in_route_rejected():
    with pytest.raises(ValueError):
        AlertRouter("site", [MemoryChannel("ops")], [Route(["pager"])])


# ── Webhook ───────────────────────────────────────────────────────────────────

def test_webhook_signs_payload_and_requires_https():
    sent = []

    def transport(url, body, headers, timeout):
        sent.append((url, body, headers))
        return 200

    r = AlertRouter("site", [WebhookChannel("soc", "https://soc.example.com/hook", SECRET, transport=transport)],
                    [Route(["soc"])])
    r.ingest(ev(), 0)
    url, body, headers = sent[0]
    verify(SECRET, body, headers)
    payload = json.loads(body)
    assert payload["event"] == "created" and payload["alert"]["kind"] == "perimeter_intrusion"
    with pytest.raises(ValueError):
        WebhookChannel("x", "http://soc.example.com/hook", SECRET)
    with pytest.raises(ValueError):
        WebhookChannel("x", "https://user:pw@soc.example.com/hook", SECRET)
    WebhookChannel("dev", "http://localhost:8080/hook", SECRET)       # local development is fine
    with pytest.raises(SignatureError):
        WebhookChannel("x", "https://soc.example.com/hook", b"short")


def test_webhook_retries_5xx_but_not_4xx():
    calls = []
    codes = iter([503, 500, 200])
    ok = WebhookChannel("soc", "https://soc.example.com", SECRET, retries=2, sleep=lambda s: None,
                        transport=lambda *a: calls.append(1) or next(codes))
    r = AlertRouter("site", [ok], [Route(["soc"])])
    r.ingest(ev(), 0)
    assert len(calls) == 3 and r._failed == []
    bad = WebhookChannel("soc", "https://soc.example.com", SECRET, sleep=lambda s: None,
                         transport=lambda *a: calls.append(1) or 401)
    calls.clear()
    assert not bad.send(r.open_alerts()[0], "created") and len(calls) == 1


# ── Signing / stream tokens ───────────────────────────────────────────────────

def test_signature_tamper_and_replay():
    h = sign(SECRET, b"body", timestamp=1000)
    verify(SECRET, b"body", h, now=1100)
    with pytest.raises(SignatureError):
        verify(SECRET, b"other", h, now=1100)
    with pytest.raises(SignatureError):
        verify(SECRET, b"body", h, now=5000)
    with pytest.raises(SignatureError):
        verify(SECRET, b"body", {}, now=1000)


def test_stream_tokens_are_scoped_short_lived_and_revocable():
    iss = StreamTokenIssuer(SECRET, ttl_s=300)
    tok = iss.issue("guard-7", "drone/sa-1/rgb", now=1000)
    assert iss.validate(tok, "drone/sa-1/rgb", now=1100)["sub"] == "guard-7"
    with pytest.raises(TokenError):
        iss.validate(tok, "drone/sa-2/rgb", now=1100)
    with pytest.raises(TokenError):
        iss.validate(tok, "drone/sa-1/rgb", now=1300)
    forged = tok[:-2] + ("AA" if not tok.endswith("AA") else "BB")
    with pytest.raises(TokenError):
        iss.validate(forged, "drone/sa-1/rgb", now=1100)
    with pytest.raises(TokenError):
        StreamTokenIssuer(b"x" * 32).validate(tok, "drone/sa-1/rgb", now=1100)
    iss.revoke(tok)
    with pytest.raises(TokenError):
        iss.validate(tok, "drone/sa-1/rgb", now=1100)
    long = iss.issue("g", "s", ttl_s=10**6, now=0)
    with pytest.raises(TokenError):
        iss.validate(long, "s", now=3601)                     # capped at max_ttl_s
    with pytest.raises(TokenError):
        iss.issue("g", "s", role="admin")
