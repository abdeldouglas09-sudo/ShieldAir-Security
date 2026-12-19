"""Guards that keep the human in the loop for possible-weapon alerts: the signed operator
review endpoint and CLI, mandatory dispatch channels, the main-stream rule for weapon
cameras, and the drone pre-confirmation toggle."""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml

from shieldair import __main__ as cli
from shieldair.config import ConfigError, load_site, main_stream_problem
from shieldair.notifications.channels import MemoryChannel
from shieldair.notifications.review import ReviewAudit, ReviewServer, list_pending, send_review
from shieldair.notifications.router import AlertRouter, Route
from shieldair.service import SecurityOperations
from shieldair.vision.detection import SecurityEvent, Severity
from shieldair.vision.pipeline import FrameResult

TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "site_profile.yaml"
SECRET = "r" * 40


def template() -> dict:
    return yaml.safe_load(TEMPLATE.read_text())


def weapon_event(zone="door", position=None):
    return SecurityEvent("possible_weapon", Severity.CRITICAL, zone, "possible handgun", position=position,
                         confidence=0.8, review_required=True)


@pytest.fixture
def gate(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    soc, dispatch = MemoryChannel("soc"), MemoryChannel("dispatch")
    router = AlertRouter("s", [soc, dispatch], [Route(["soc", "dispatch"], Severity.LOW)],
                         dispatch_channels=["dispatch"])
    audit = ReviewAudit(str(tmp_path / "audit.jsonl"))
    srv = ReviewServer(router, SECRET.encode(), listen="127.0.0.1:0", audit=audit).start()
    yield router, soc, dispatch, srv, tmp_path / "audit.jsonl"
    srv.close()


# ── 1. Operator review endpoint ───────────────────────────────────────────────

def test_signed_confirm_dispatches_and_is_audited(gate):
    router, soc, dispatch, srv, audit_path = gate
    al = router.ingest(weapon_event(), 10)
    assert dispatch.sent == []
    status, body = list_pending(srv.url, SECRET.encode())
    assert status == 200 and [a["id"] for a in body["pending"]] == [al.id]

    status, body = send_review(srv.url, SECRET.encode(), al.id, "confirm", "guard-7", "handgun visible in clip")
    assert status == 200 and body["alert"]["review"] == "confirmed"
    assert [e for e, _ in dispatch.sent] == ["confirmed"]
    p = dispatch.sent[0][1]
    assert p["reviewed_by"] == "guard-7" and p["review_reason"] == "handgun visible in clip" and p["reviewed_at"]
    entry = json.loads(audit_path.read_text().splitlines()[-1])
    assert entry["result"] == "confirmed" and entry["by"] == "guard-7" and entry["alert_id"] == al.id
    assert entry["reason"] == "handgun visible in clip" and entry["at"].endswith("+00:00")

    # replaying the same confirm changes nothing
    status, _ = send_review(srv.url, SECRET.encode(), al.id, "confirm", "guard-7", "again")
    assert status == 409 and len(dispatch.sent) == 1


def test_reject_closes_without_dispatch(gate):
    router, soc, dispatch, srv, _ = gate
    al = router.ingest(weapon_event(), 0)
    status, body = send_review(srv.url, SECRET.encode(), al.id, "reject", "guard-2", "umbrella, not a gun")
    assert status == 200 and body["alert"]["review"] == "rejected" and body["alert"]["status"] == "resolved"
    assert dispatch.sent == []


def test_unsigned_forged_and_incomplete_reviews_are_refused(gate):
    router, soc, dispatch, srv, audit_path = gate
    al = router.ingest(weapon_event(), 0)
    body = json.dumps({"decision": "confirm", "by": "x", "reason": "y"}).encode()
    req = urllib.request.Request(f"{srv.url}/alerts/{al.id}/review", data=body, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with pytest.raises(urllib.error.HTTPError) as exc:
        opener.open(req, timeout=5)
    assert exc.value.code == 401                                            # no signature
    assert send_review(srv.url, b"w" * 40, al.id, "confirm", "x", "y")[0] == 401    # wrong secret
    assert send_review(srv.url, SECRET.encode(), al.id, "confirm", "guard-7", "")[0] == 400   # no reason
    assert send_review(srv.url, SECRET.encode(), al.id, "confirm", "", "seen")[0] == 400      # no operator
    assert send_review(srv.url, SECRET.encode(), al.id, "dispatch", "g", "seen")[0] == 400    # bad decision
    assert send_review(srv.url, SECRET.encode(), "s-999999", "confirm", "g", "seen")[0] == 404
    normal = router.ingest(SecurityEvent("perimeter_intrusion", Severity.HIGH, "yard", "x"), 1)
    assert send_review(srv.url, SECRET.encode(), normal.id, "confirm", "g", "seen")[0] == 409  # nothing to review
    assert al.review == "pending" and all(p["id"] != al.id for _, p in dispatch.sent)
    results = [json.loads(x)["status"] for x in audit_path.read_text().splitlines()]
    assert results == [401, 401, 400, 400, 400, 404, 409]                 # refusals are audited too


def test_review_server_rejects_short_secret():
    router = AlertRouter("s", [MemoryChannel("soc")], [Route(["soc"])])
    with pytest.raises(Exception, match="at least"):
        ReviewServer(router, b"short", listen="127.0.0.1:0")


def test_review_cli_lists_and_confirms(gate, tmp_path, monkeypatch, capsys):
    router, soc, dispatch, srv, _ = gate
    al = router.ingest(weapon_event(), 0)
    monkeypatch.setenv("SHIELDAIR_REVIEW_SECRET", SECRET)
    site = str(TEMPLATE)
    assert cli.main(["review", site, "--list", "--url", srv.url]) == 0
    assert al.id in capsys.readouterr().out
    assert cli.main(["review", site, al.id, "--confirm", "--url", srv.url]) == 2       # --by / --reason needed
    assert cli.main(["review", site, al.id, "--confirm", "--by", "guard-7", "--reason", "seen on clip",
                     "--url", srv.url]) == 0
    assert "dispatch channels notified" in capsys.readouterr().out
    assert [e for e, _ in dispatch.sent] == ["confirmed"]
    assert cli.main(["review", site, al.id, "--reject", "--by", "g", "--reason", "late", "--url", srv.url]) == 1
    monkeypatch.delenv("SHIELDAIR_REVIEW_SECRET")
    assert cli.main(["review", site, "--list", "--url", srv.url]) == 2


# ── 2. dispatch_channels required with a weapon profile ───────────────────────

def test_weapon_profile_requires_dispatch_and_review_config():
    r = template()
    r["notifications"]["dispatch_channels"] = []
    with pytest.raises(ConfigError, match="dispatch_channels"):
        load_site(r)
    r = template()
    del r["notifications"]["dispatch_channels"]
    with pytest.raises(ConfigError, match="dispatch_channels"):
        load_site(r)
    r = template()
    r["notifications"]["dispatch_channels"] = ["pager"]
    with pytest.raises(ConfigError, match="unknown channel 'pager'"):
        load_site(r)
    r = template()
    r["notifications"]["channels"] = []
    r["notifications"]["routes"] = []
    r["notifications"]["escalation_channels"] = []
    with pytest.raises(ConfigError, match="unknown channel"):
        load_site(r)
    r = template()
    del r["notifications"]["review"]
    with pytest.raises(ConfigError, match="review.secret_env"):
        load_site(r)
    r = template()
    r["notifications"]["dispatch_channels"] = ["log", "dispatch", "responders"]
    with pytest.raises(ConfigError, match="review channel"):
        load_site(r)
    # without a weapon profile none of this is required
    r = template()
    r["profiles"] = [p for p in r["profiles"] if p["type"] != "weapon"]
    r["notifications"]["dispatch_channels"] = []
    del r["notifications"]["review"]
    load_site(r)


# ── 3. Main-stream rule ───────────────────────────────────────────────────────

@pytest.mark.parametrize("src,ok", [
    ("rtsp://u:p@10.0.0.5:554/stream1", True),
    ("rtsp://u:p@10.0.0.5:554/stream2", False),
    ("rtsp://cam/Streaming/Channels/101", True),
    ("rtsp://cam/Streaming/Channels/102", False),
    ("rtsp://cam/cam/realmonitor?channel=1&subtype=0", True),
    ("rtsp://cam/cam/realmonitor?channel=1&subtype=1", False),
    ("rtsp://cam/live/sub", False),
    ("clip.mp4", False),
    ("0", False),
])
def test_main_stream_problem(src, ok):
    assert (main_stream_problem(src) is None) == ok


def entry(r):
    return next(c for c in r["cameras"] if c["name"] == "entry-tapo")


def test_weapon_camera_must_use_main_stream_in_config():
    r = template()
    entry(r)["source"] = entry(r)["source"].replace("stream1", "stream2")
    with pytest.raises(ConfigError, match="substream"):
        load_site(r)
    r = template()
    entry(r)["source"] = "/clips/door.mp4"
    with pytest.raises(ConfigError, match="allow-clip-replay"):
        load_site(r)
    r = template()
    entry(r)["source"] = "${ENTRY_CAM_URL}"                    # checked by detect once expanded
    load_site(r)
    r = template()                                             # substreams stay fine for other cameras
    assert "stream2" in next(c for c in r["cameras"] if c["name"] == "garage-tapo")["source"]


def test_detect_checks_weapon_stream_at_runtime(tmp_path, monkeypatch, capsys):
    r = template()
    entry(r)["source"] = "${ENTRY_CAM_URL}"
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump(r))
    monkeypatch.setattr("shieldair.vision.yolo.YoloDetector", lambda *a, **k: None)
    monkeypatch.setenv("ENTRY_CAM_URL", "rtsp://u:p@10.0.0.9:554/stream2")
    assert cli.main(["detect", str(site), "--camera", "entry-tapo", "--no-evidence"]) == 2
    assert "substream" in capsys.readouterr().err
    sub = ["detect", str(TEMPLATE), "--camera", "entry-tapo", "--source", "rtsp://cam/stream2", "--no-evidence"]
    assert cli.main(sub + ["--allow-clip-replay"]) == 2       # the flag never allows a substream
    clip = ["detect", str(TEMPLATE), "--camera", "entry-tapo", "--source", str(tmp_path / "door.mp4")]
    monkeypatch.setenv("SHIELDAIR_DISPATCH_SECRET", SECRET)
    monkeypatch.setenv("SHIELDAIR_RESPONDER_SECRET", SECRET)
    assert cli.main(clip + ["--allow-clip-replay", "--alerts", "--no-evidence"]) == 2   # replays never page
    assert "cannot be combined with --alerts" in capsys.readouterr().err


# ── 4. Drone observation before confirmation: explicit toggle ─────────────────

def ops_with(toggle: bool, tmp_path):
    r = template()
    r["fleet"]["drones"] = [{"id": "sa-1", "type": "sim"}]
    r["fleet"]["investigate_on_pending_review"] = toggle
    r["evidence"]["dir"] = None
    cfg = load_site(r)
    assert cfg.investigate_on_pending_review is toggle
    ops = SecurityOperations(cfg, detector=lambda *a: [], channels=[MemoryChannel("log"), MemoryChannel("dispatch"),
                                                                    MemoryChannel("responders")])
    calls = []
    ops.fleet.investigate = lambda point, now, hour=None, reason="": calls.append((point, reason)) or "sa-1"
    ev = weapon_event(position=(5.0, -40.0))
    ops.camera_pipelines["entry-tapo"].process = lambda *a, **k: FrameResult(np.zeros((4, 4, 3), np.uint8), [], [ev])
    return ops, calls


def test_pending_weapon_alert_sends_drone_only_when_toggle_on(tmp_path):
    ops, calls = ops_with(True, tmp_path)
    ops.on_camera_frame("entry-tapo", None, 1.0, hour=14)
    assert len(calls) == 1 and "possible_weapon" in calls[0][1]

    ops, calls = ops_with(False, tmp_path)
    ops.on_camera_frame("entry-tapo", None, 1.0, hour=14)
    assert calls == []                                              # waits for a person
    al = next(a for a in ops.router.alerts.values() if a.kind == "possible_weapon")
    ops.router.confirm(al.id, "guard-7", 5.0, reason="seen")
    assert len(calls) == 1 and calls[0][1].startswith("confirmed possible_weapon")
    assert abs(calls[0][0][0] - 5.0) < 0.5 and abs(calls[0][0][1] + 40.0) < 0.5


def test_toggle_defaults_on_and_is_documented():
    assert load_site(template()).investigate_on_pending_review is True
    assert "investigate_on_pending_review" in TEMPLATE.read_text()

