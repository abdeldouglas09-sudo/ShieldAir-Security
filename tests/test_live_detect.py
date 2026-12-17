"""Detector test tooling: video / RTSP sources, live privacy masking, the detect CLI."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from shieldair import __main__ as cli
from shieldair.config import PROFILE_KEYS, SCHEMA, ConfigError, load_site
from shieldair.privacy.masking import CameraPose, PrivacyMasker, ground_outside_mask
from shieldair.vision import live
from shieldair.vision.detection import Detection
from shieldair.vision.pipeline import VisionPipeline
from shieldair.vision.profiles import PerimeterIntrusionProfile
from tests.conftest import rect

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "config" / "site_profile.yaml"
cv2 = pytest.importorskip("cv2")


# ── Sources ───────────────────────────────────────────────────────────────────

def test_env_expansion_and_redaction(monkeypatch):
    monkeypatch.setenv("CAM_USER", "admin")
    monkeypatch.setenv("CAM_PASS", "s3cret")
    url = live.expand_env("rtsp://${CAM_USER}:${CAM_PASS}@10.0.0.5:554/stream1")
    assert url == "rtsp://admin:s3cret@10.0.0.5:554/stream1"
    assert "s3cret" not in live.redact_url(url) and live.redact_url(url).endswith("10.0.0.5:554/stream1")
    assert live.redact_url("clip.mp4") == "clip.mp4"
    monkeypatch.delenv("CAM_PASS")
    with pytest.raises(KeyError):
        live.expand_env("rtsp://${CAM_USER}:${CAM_PASS}@x/stream1")


def make_video(path: Path, n=12, w=160, h=120, fps=10):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n):
        wr.write(np.full((h, w, 3), 128 + i, np.uint8))
    wr.release()
    return path


def test_file_source_uses_video_time(tmp_path):
    src = live.FrameSource(str(make_video(tmp_path / "clip.mp4")))
    frames = list(src)
    assert len(frames) == 12 and src.fps == pytest.approx(10)
    assert frames[5][0] == pytest.approx(0.5)


class FakeCap:
    def __init__(self, frames, opened=True):
        self.frames, self.opened = list(frames), opened

    def isOpened(self):
        return self.opened

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def get(self, prop):
        return 15.0

    def release(self):
        pass


def test_rtsp_source_reconnects_after_a_drop():
    caps = iter([FakeCap([np.zeros((4, 4, 3), np.uint8)] * 3), FakeCap([], opened=False),
                 FakeCap([np.ones((4, 4, 3), np.uint8)] * 3)])
    src = live.FrameSource("rtsp://u:p@cam/stream2", capture_factory=lambda _: next(caps, FakeCap([], opened=False)),
                           sleep=lambda s: None)
    got = []
    for _, frame in src:
        got.append(int(frame.max()))
        if got and got[-1] == 1:
            break
    assert 1 in got and src.reconnects >= 2


def test_rtsp_source_that_never_opens_raises():
    src = live.FrameSource("rtsp://cam/stream1", reconnect=False,
                           capture_factory=lambda _: FakeCap([], opened=False))
    with pytest.raises(RuntimeError, match="cannot open"):
        list(src)


# ── Live masking ──────────────────────────────────────────────────────────────

POLE = CameraPose(0, -95, 4, 0, 30, 100, 55)       # 4 m pole on the south fence, looking north


def test_ground_outside_mask_hides_neighbours_and_sky():
    site = rect(-150, -100, 150, 100)
    m = ground_outside_mask(POLE, site, 320, 180)
    assert not m[-10:, 140:180].any()               # ground just in front of the camera: on site
    level = CameraPose(0, -95, 4, 0, 10, 100, 55)   # tilted up: the top of the frame is sky
    lm = ground_outside_mask(level, site, 320, 180)
    assert lm[:10].all() and not lm[-10:, 140:180].any()
    yard = ground_outside_mask(POLE, rect(-150, -100, 150, -60), 320, 180)
    assert yard[:10].all()                          # far ground beyond a small yard: masked
    near_only = ground_outside_mask(CameraPose(0, -95, 4, 0, 30, 100, 55), rect(-10, -100, 10, -80), 320, 180)
    assert near_only.mean() > m.mean()              # a smaller watch area masks more
    no_sky = ground_outside_mask(CameraPose(0, -95, 4, 0, 5, 100, 55), site, 320, 180, mask_sky=False)
    assert not no_sky[0].all()


def test_masker_combines_sources_and_caches_fixed_pose():
    m = PrivacyMasker([], image_masks=[[(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)]], watch_area=rect(-150, -100, 150, 100))
    a = m.mask(POLE, 160, 90)
    assert a[:20, :60].all() and m.mask(POLE, 160, 90) is a       # cached for a fixed camera
    only_image = PrivacyMasker([], image_masks=[[(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)]])
    assert not only_image.needs_pose and only_image.mask(None, 160, 90)[:40, :70].all()


class ScriptedDetector:
    def __init__(self, dets):
        self.dets, self.frames = dets, []

    def detect(self, frame, sensor="rgb"):
        self.frames.append(frame.copy())
        return [Detection(d.label, d.confidence, d.x1, d.y1, d.x2, d.y2, d.track_id) for d in self.dets]


def test_run_detection_writes_only_masked_frames_and_reports_events(tmp_path):
    video = make_video(tmp_path / "in.mp4", n=10, w=320, h=180)
    masker = PrivacyMasker([], image_masks=[[(0, 0), (0.3, 0), (0.3, 0.3), (0, 0.3)]],
                           watch_area=rect(-150, -100, 150, 100))
    det = ScriptedDetector([Detection("person", 0.9, 0.45, 0.6, 0.55, 0.95, 4),       # on site, near the pole
                            Detection("person", 0.9, 0.0, 0.0, 0.1, 0.1, 5)])        # inside the image mask
    pipe = VisionPipeline(det, [PerimeterIntrusionProfile("site", rect(-150, -100, 150, 100))], masker=masker)
    events = []
    out = tmp_path / "out.mp4"
    stats = live.run_detection(live.FrameSource(str(video)), pipe, POLE, every=2, sink=live.VideoSink(str(out), 5),
                               on_event=events.append)
    assert stats.frames == 10 and stats.processed == 5
    assert stats.dropped_private == 5 and stats.detections == 5
    assert events and events[0]["kind"] == "perimeter_intrusion" and "t" in events[0]
    mask = masker.mask(POLE, 320, 180)
    assert all((f[mask] == 0).all() for f in det.frames)       # detector never saw private pixels
    cap = cv2.VideoCapture(str(out))
    ok, frame = cap.read()
    assert ok and frame[32:50, 5:90].max() < 40                # recorded video is masked too (codec noise only)


def test_detect_cli_with_site_camera(tmp_path, monkeypatch, capsys):
    video = make_video(tmp_path / "gate.mp4", n=6, w=320, h=180)
    raw = yaml.safe_load(TEMPLATE.read_text())
    raw["cameras"][0]["source"] = str(video)
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump(raw))

    class FakeYolo:
        def __init__(self, weights, **kw):
            self.weights = weights

        def detect(self, frame, sensor="rgb"):
            return [Detection("person", 0.9, 0.45, 0.6, 0.55, 0.95, 1), Detection("cow", 0.9, 0.1, 0.6, 0.2, 0.9)]

    monkeypatch.setattr("shieldair.vision.yolo.YoloDetector", FakeYolo)
    ev_file = tmp_path / "events.jsonl"
    rc = cli.main(["detect", str(site), "--camera", "garage-tapo", "--out", str(tmp_path / "o.mp4"),
                   "--events", str(ev_file), "--hour", "23"])
    assert rc == 0
    out, err = capsys.readouterr()
    assert "frames 6" in err and (tmp_path / "o.mp4").exists()
    assert "detections 6" in err                       # the cow was filtered out
    assert cli.main(["detect", "--camera", "x"]) == 2
    assert cli.main(["detect", str(site), "--camera", "nope"]) == 2
    assert cli.main(["detect"]) == 2


def test_detect_cli_reports_missing_camera_password(monkeypatch, capsys):
    monkeypatch.delenv("TAPO_USER", raising=False)
    monkeypatch.setattr("shieldair.vision.yolo.YoloDetector", lambda *a, **k: None)
    assert cli.main(["detect", str(TEMPLATE), "--camera", "garage-tapo"]) == 2
    assert "TAPO_USER" in capsys.readouterr().err


class _T(list):
    """Stands in for a torch tensor: .int() and .tolist() are all the parser uses."""

    def int(self):
        return _T(int(x) for x in self)

    def tolist(self):
        return list(self)


def test_yolo_detector_parses_ultralytics_results(monkeypatch):
    calls = []

    class FakeYOLO:
        def __init__(self, weights):
            calls.append(weights)

        def track(self, frame, **kw):
            assert frame.ndim == 3 and kw["persist"] is True
            boxes = types.SimpleNamespace(xyxy=_T([[10, 20, 50, 100], [0, 0, 5, 5]]), conf=_T([0.8, 0.9]),
                                          cls=_T([0, 19]), id=_T([7, 8]))
            boxes.__len__ = lambda self=boxes: 2
            return [types.SimpleNamespace(names={0: "person", 19: "cow"}, boxes=_Boxes(boxes))]

    class _Boxes:
        def __init__(self, ns):
            self.__dict__.update(ns.__dict__)

        def __len__(self):
            return len(self.conf)

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    from shieldair.vision.yolo import YoloDetector

    d = YoloDetector({"rgb": "rgb.pt", "thermal": "thermal.pt"})
    out = d.detect(np.zeros((200, 100), np.uint8), sensor="thermal")      # 1-channel thermal frame
    assert calls == ["thermal.pt"]
    assert len(out) == 1 and out[0].label == "person" and out[0].track_id == 7 and out[0].sensor == "thermal"
    assert out[0].x1 == pytest.approx(0.1) and out[0].y2 == pytest.approx(0.5)


# ── Template / schema ─────────────────────────────────────────────────────────

def test_template_loads_and_documents_every_field():
    cfg = load_site(TEMPLATE)
    assert cfg.site_type == "apartment" and cfg.camera("garage-tapo").masker is not None
    raw = yaml.safe_load(TEMPLATE.read_text())

    def keys(d):
        return set(d) if isinstance(d, dict) else set()

    seen = {"": keys(raw), "site": keys(raw["site"]), "airspace": keys(raw["airspace"]),
            "privacy": keys(raw["privacy"]), "fleet": keys(raw["fleet"]), "fleet.spec": keys(raw["fleet"]["spec"]),
            "notifications": keys(raw["notifications"])}
    for sec, path in (("airspace.zones[]", ("airspace", "zones")), ("privacy.facades[]", ("privacy", "facades")),
                      ("fleet.drones[]", ("fleet", "drones")),
                      ("notifications.channels[]", ("notifications", "channels")),
                      ("notifications.routes[]", ("notifications", "routes"))):
        seen[sec] = set().union(*(keys(x) for x in raw[path[0]][path[1]]))
    seen["cameras[]"] = set().union(*(keys(c) for c in raw["cameras"]))
    text = TEMPLATE.read_text()
    for sec, allowed in SCHEMA.items():
        missing = allowed - seen.get(sec, set())
        # fleet.stations is shown commented out in the template
        missing = {k for k in missing if f"{k}:" not in text}
        assert not missing, f"{sec or 'top level'}: not documented in site_profile.yaml: {sorted(missing)}"
    for kind, allowed in PROFILE_KEYS.items():
        doc = set().union(*(keys(p) for p in raw["profiles"] if p["type"] == kind))
        assert allowed <= doc, f"profile {kind}: undocumented {sorted(allowed - doc)}"


@pytest.mark.parametrize("path,key", [(("site",), "nmae"), (("airspace", "zones", 0), "standof_m"),
                                      (("fleet", "spec"), "reserve_pct"), (("cameras", 0), "fov"),
                                      (("profiles", 0), "armed")])
def test_unknown_keys_are_rejected(path, key):
    raw = yaml.safe_load(TEMPLATE.read_text())
    node = raw
    for p in path:
        node = node[p]
    node[key] = 1
    with pytest.raises(ConfigError, match="unknown keys"):
        load_site(raw)


def test_camera_needs_pose_for_outside_masking():
    raw = yaml.safe_load(TEMPLATE.read_text())
    del raw["cameras"][0]["position"]
    with pytest.raises(ConfigError, match="mask_outside_site"):
        load_site(raw)
    raw["cameras"][0]["mask_outside_site"] = False
    assert load_site(raw).camera("garage-tapo").pose is None
