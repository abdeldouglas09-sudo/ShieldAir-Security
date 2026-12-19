"""Evidence recording and `shieldair detect --alerts` (signed webhooks). Needs OpenCV."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from shieldair import __main__ as cli
from shieldair.comms.signing import verify
from shieldair.notifications.channels import MemoryChannel
from shieldair.notifications.router import AlertRouter, Route
from shieldair.privacy.masking import PrivacyMasker
from shieldair.service import CameraRunner
from shieldair.vision.detection import Detection, Severity
from shieldair.vision.evidence import EvidenceRecorder
from shieldair.vision.pipeline import VisionPipeline
from shieldair.vision.profiles import PerimeterIntrusionProfile
from tests.conftest import rect

cv2 = pytest.importorskip("cv2")
TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "site_profile.yaml"
SECRET = "x" * 40


class Fake:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, frame, sensor="rgb"):
        return [Detection(d.label, d.confidence, d.x1, d.y1, d.x2, d.y2, d.track_id) for d in self.dets]


def test_evidence_is_masked_and_attached_to_the_alert(tmp_path):
    from shieldair.privacy.masking import CameraPose

    pose = CameraPose(0, 0, 40, 0, 90)
    masker = PrivacyMasker([], image_masks=[[(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)]])
    pipe = VisionPipeline(Fake([Detection("person", 0.9, 0.6, 0.6, 0.8, 0.9, 1)]),
                          [PerimeterIntrusionProfile("all", rect(-100, -100, 100, 100), confirm_frames=3,
                                                     confirm_s=0.2)], masker=masker)
    sink = MemoryChannel("ops")
    router = AlertRouter("site", [sink], [Route(["ops"], Severity.LOW)])
    rec = EvidenceRecorder(tmp_path, pre_s=1.0, post_s=0.5, camera="gate", site="site")
    runner = CameraRunner(router, rec, meta={"model": "yolov8n.pt"})
    frame = np.zeros((120, 160, 3), np.uint8)
    frame[:, :80], frame[:, 80:] = (40, 120, 230), (200, 230, 30)        # colour daylight scene
    for i in range(20):
        runner(i * 0.1, pipe.process(frame, pose, i * 0.1, hour=23))
    runner.close()
    (al,) = router.alerts.values()
    d = tmp_path / al.id
    assert sorted(Path(p).name for p in al.evidence) == ["clip.mp4", "meta.json", "snapshot.jpg"]
    snap = cv2.imread(str(d / "snapshot.jpg"))
    assert snap[28:58, 5:75].max() < 40                      # masked quarter stays black (below the event text)
    meta = json.loads((d / "meta.json").read_text())
    assert meta["privacy_masked"] and meta["kind"] == "perimeter_intrusion" and meta["camera"] == "gate"
    assert meta["condition"] == "day" and meta["confidence"] == 0.9 and meta["boxes"] and meta["recorded_at_utc"]
    cap = cv2.VideoCapture(str(d / "clip.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 7       # 3 pre-alert frames (incl. alert) + 0.5 s after
    events = [e for e, _ in sink.sent]
    assert events == ["created", "evidence"] and sink.sent[1][1]["evidence"]


def make_video(path, n=30, w=320, h=180, fps=10):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for _ in range(n):
        img = np.zeros((h, w, 3), np.uint8)
        img[:, : w // 2] = (40, 120, 200)
        img[:, w // 2:] = (90, 200, 30)
        wr.write(img)
    wr.release()
    return path


def test_detect_cli_sends_signed_alerts_and_saves_evidence(tmp_path, monkeypatch, capsys):
    video = make_video(tmp_path / "gate.mp4")
    raw = yaml.safe_load(TEMPLATE.read_text())
    raw["cameras"][0]["source"] = str(video)
    raw["profiles"][0]["polygon"] = [list(p) for p in raw["site"]["boundary"]]   # whole site armed
    raw["notifications"]["routes"] = [{"channels": ["dispatch"], "min_severity": "low"}]
    raw["evidence"]["dir"] = str(tmp_path / "ev")
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump(raw))

    class FakeYolo:
        def __init__(self, weights, **kw):
            pass

        def detect(self, frame, sensor="rgb"):
            return [Detection("person", 0.9, 0.45, 0.6, 0.55, 0.95, 1)]

    posts = []

    def transport(url, body, headers, timeout):
        verify(SECRET.encode(), body, headers)                # every webhook is HMAC-signed
        posts.append(json.loads(body))
        return 200

    monkeypatch.setattr("shieldair.vision.yolo.YoloDetector", FakeYolo)
    monkeypatch.setattr("shieldair.notifications.channels._urllib_transport", transport)
    monkeypatch.setenv("SHIELDAIR_DISPATCH_SECRET", SECRET)
    monkeypatch.setenv("SHIELDAIR_RESPONDER_SECRET", SECRET)
    monkeypatch.setenv("SHIELDAIR_REVIEW_SECRET", SECRET)
    raw["notifications"]["review"]["audit_log"] = str(tmp_path / "audit.jsonl")
    site.write_text(yaml.safe_dump(raw))
    rc = cli.main(["detect", str(site), "--camera", "garage-tapo", "--hour", "23", "--alerts",
                   "--review-listen", "127.0.0.1:0"])
    assert rc == 0
    err = capsys.readouterr().err
    assert "alerts 1" in err and "conditions {'day': 30}" in err
    kinds = [(p["event"], p["alert"]["kind"]) for p in posts]
    assert kinds[0] == ("created", "perimeter_intrusion") and ("evidence", "perimeter_intrusion") in kinds
    assert len([k for k in kinds if k[0] == "created"]) == 1  # 30 frames, one alert
    ev = posts[[e for e, _ in kinds].index("evidence")]["alert"]["evidence"]
    assert any(p.endswith("snapshot.jpg") for p in ev) and Path(ev[0]).exists()

    posts.clear()
    assert cli.main(["detect", str(site), "--camera", "garage-tapo", "--hour", "23", "--no-evidence"]) == 0
    assert posts == []                                         # without --alerts nothing leaves the machine
    assert "local only" in capsys.readouterr().err
    monkeypatch.delenv("SHIELDAIR_DISPATCH_SECRET")
    assert cli.main(["detect", str(site), "--camera", "garage-tapo", "--alerts"]) == 2


def test_detect_cli_forced_night_and_weapon_model_warning(tmp_path, monkeypatch, capsys):
    video = make_video(tmp_path / "door.mp4", n=5)
    site = TEMPLATE                                    # entry-tapo stays on its main stream in the config

    class FakeYolo:
        def __init__(self, weights, **kw):
            pass

        def detect(self, frame, sensor="rgb"):
            return []

    monkeypatch.setattr("shieldair.vision.yolo.YoloDetector", FakeYolo)
    base = ["detect", str(site), "--camera", "entry-tapo", "--source", str(video), "--condition", "night",
            "--no-evidence"]
    assert cli.main(base) == 2                          # a clip on a weapon camera needs the explicit flag
    assert "--allow-clip-replay" in capsys.readouterr().err
    assert cli.main(base + ["--allow-clip-replay"]) == 0
    err = capsys.readouterr().err
    assert "need --weapon-model" in err and "conditions {'night': 5}" in err and "local test only" in err


def test_local_webhook_receiver_accepts_signed_and_rejects_forged(tmp_path, capsys, monkeypatch):
    import importlib.util
    import threading
    from http.server import HTTPServer

    from shieldair.notifications.channels import WebhookChannel
    from shieldair.notifications.models import Alert

    spec = importlib.util.spec_from_file_location("rx", Path(__file__).resolve().parent.parent / "scripts" /
                                                  "webhook_receiver.py")
    rx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rx)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")         # never send a local test through an HTTP proxy
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    log = tmp_path / "rx.jsonl"
    srv = HTTPServer(("127.0.0.1", 0), rx.make_handler(SECRET.encode(), str(log)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/alerts"
    al = Alert("s-1", "s", "perimeter_intrusion", Severity.HIGH, "yard", "1 person inside yard", 0, 0)
    try:
        assert WebhookChannel("ok", url, SECRET.encode(), retries=0).send(al, "created")
        assert not WebhookChannel("forged", url, b"y" * 40, retries=0).send(al, "created")
    finally:
        srv.shutdown()
    out = capsys.readouterr().out
    assert "created" in out and "REJECTED" in out
    assert len(log.read_text().splitlines()) == 1
