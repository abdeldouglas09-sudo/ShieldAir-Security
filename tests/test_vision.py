import numpy as np
import pytest

from shieldair.privacy.masking import CameraPose, FacadeMask, PrivacyMasker
from shieldair.vision.detection import Detection, Severity, ground_point
from shieldair.vision.pipeline import VisionPipeline
from shieldair.vision.profiles import (CrowdMonitoringProfile, DetectionProfile, LoiteringProfile, NamedArea,
                                       PerimeterIntrusionProfile, UnauthorizedVehicleProfile, build_profiles)
from tests.conftest import rect


def det(label, xy, tid=None, conf=0.9, sensor="rgb"):
    return Detection(label, conf, 0.4, 0.4, 0.6, 0.6, track_id=tid, sensor=sensor, ground=xy)


def test_ground_point_nadir_and_oblique():
    nadir = CameraPose(10, 20, 50, 0, 90)
    assert ground_point(nadir, 0.5, 0.5) == pytest.approx((10, 20), abs=1e-6)
    oblique = CameraPose(0, 0, 50, 90, 45)          # looking east, 45 deg down
    x, y = ground_point(oblique, 0.5, 0.5)
    assert x == pytest.approx(50, abs=1e-6) and y == pytest.approx(0, abs=1e-6)
    assert ground_point(CameraPose(0, 0, 50, 0, 0), 0.5, 0.2) is None   # above the horizon


# ── Profiles ──────────────────────────────────────────────────────────────────

def test_perimeter_intrusion_approach_and_armed_hours():
    p = PerimeterIntrusionProfile("yard", rect(0, 0, 100, 100), approach_buffer_m=10, armed_hours=(18, 6))
    evs = p.evaluate([det("person", (50, 50), 1), det("truck", (105, 50), 2), det("person", (300, 300))],
                     now=0, hour=23)
    kinds = {e.kind: e for e in evs}
    assert kinds["perimeter_intrusion"].severity is Severity.HIGH and kinds["perimeter_intrusion"].count == 1
    assert kinds["perimeter_approach"].severity is Severity.LOW
    assert p.evaluate([det("person", (50, 50))], now=0, hour=12) == []      # disarmed in the day
    assert p.evaluate([det("person", (50, 50), conf=0.1)], now=0, hour=23) == []


def test_vehicle_dwell_reported_once_and_allowed_hours():
    p = UnauthorizedVehicleProfile("lanes", [NamedArea("fire-lane", rect(0, 0, 20, 100))], min_dwell_s=30,
                                   allowed_hours=(6, 20))
    car = det("car", (10, 50), tid=7)
    assert p.evaluate([car], 0, hour=22) == []
    assert p.evaluate([car], 20, hour=22) == []
    evs = p.evaluate([car], 31, hour=22)
    assert len(evs) == 1 and evs[0].kind == "unauthorized_vehicle" and evs[0].zone == "fire-lane"
    assert p.evaluate([car], 40, hour=22) == []                  # reported once
    assert p.evaluate([det("car", (10, 50), tid=8)], 100, hour=12) == []   # allowed hours
    assert p.evaluate([det("person", (10, 50), tid=9)], 200, hour=22) == []


def test_crowd_density_and_surge():
    zone = NamedArea("pit", rect(0, 0, 10, 10))               # 100 m2
    p = CrowdMonitoringProfile("crowd", [zone], warn_density=2.0, critical_density=4.0, surge_min_count=20,
                               surge_ratio=1.5, surge_window_s=60)

    def people(n):
        return [det("person", (1 + (i % 9), 1 + (i // 9) % 9)) for i in range(n)]

    assert p.evaluate(people(30), 0) == []
    evs = {e.kind: e for e in p.evaluate(people(250), 10)}
    assert evs["crowd_density"].severity is Severity.HIGH and evs["crowd_density"].count == 250
    assert evs["crowd_surge"].severity is Severity.HIGH
    evs = {e.kind: e for e in p.evaluate(people(450), 20)}
    assert evs["crowd_density"].severity is Severity.CRITICAL
    with pytest.raises(ValueError):
        CrowdMonitoringProfile("bad", [zone], warn_density=5, critical_density=1)


def test_loitering_requires_dwell_within_radius():
    p = LoiteringProfile("gate", [NamedArea("gate", rect(0, 0, 50, 50))], dwell_s=120, radius_m=5)
    evs = []
    for t in range(0, 130, 10):
        evs += p.evaluate([det("person", (20 + (t % 3), 20), tid=1)], t)
    assert len(evs) == 1 and evs[0].kind == "loitering"
    walker = LoiteringProfile("gate", None, dwell_s=60, radius_m=5)
    out = []
    for t in range(0, 200, 10):
        out += walker.evaluate([det("person", (t * 1.0, 0), tid=2)], t)   # walks 1 m/s
    assert out == []


def test_build_profiles_from_config(frame):
    pts = [list(frame.to_latlon(*p)) for p in rect(0, 0, 50, 50)]
    profiles = build_profiles([
        {"type": "perimeter", "name": "yard", "polygon": pts, "armed_hours": [18, 6]},
        {"type": "vehicle", "name": "lanes", "zones": [{"name": "l", "polygon": pts}]},
        {"type": "crowd", "name": "c", "zones": [{"name": "z", "polygon": pts}]},
        {"type": "loitering", "name": "lo"},
    ], frame)
    assert [p.kind for p in profiles] == ["perimeter", "vehicle", "crowd", "loitering"]
    with pytest.raises(ValueError):
        build_profiles([{"type": "hog_herding", "name": "x"}], frame)


# ── Pipeline ──────────────────────────────────────────────────────────────────

class FakeDetector:
    def __init__(self, dets):
        self.dets = dets
        self.seen = None

    def detect(self, frame, sensor="rgb"):
        self.seen = frame
        return [Detection(d.label, d.confidence, d.x1, d.y1, d.x2, d.y2, d.track_id) for d in self.dets]


class Boom(DetectionProfile):
    def evaluate(self, detections, now, hour=None):
        raise RuntimeError("broken profile")


POSE = CameraPose(0, 0, 40, 0, 90)     # nadir


def test_pipeline_filters_labels_georeferences_and_runs_profiles():
    dets = [Detection("person", 0.9, 0.45, 0.45, 0.55, 0.5, 1), Detection("cow", 0.9, 0.1, 0.1, 0.2, 0.2, 2),
            Detection("dog", 0.9, 0.1, 0.1, 0.2, 0.2, 3)]
    prof = PerimeterIntrusionProfile("all", rect(-100, -100, 100, 100))
    pipe = VisionPipeline(FakeDetector(dets), [Boom("boom"), prof], drone_id="d1")
    res = pipe.process(np.zeros((120, 160, 3), np.uint8), POSE, now=5)
    assert [d.label for d in res.detections] == ["person"]
    assert res.detections[0].ground == pytest.approx((0, 0), abs=1.0)
    assert len(res.events) == 1 and res.events[0].drone_id == "d1"


def test_pipeline_masks_before_detection_and_drops_private_detections():
    pose = CameraPose(0, 0, 40, 0, 20)
    masker = PrivacyMasker([FacadeMask("w", (-20, 120), (20, 120), 0, 30)], margin_px=0)
    m = masker.mask(pose, 160, 120)
    ys, xs = np.nonzero(m)
    on_balcony = Detection("person", 0.9, xs.min() / 160, ys.min() / 120, xs.max() / 160, ys.max() / 120, 1)
    fd = FakeDetector([on_balcony])
    res = VisionPipeline(fd, [], masker=masker).process(np.full((120, 160, 3), 255, np.uint8), pose, now=0)
    assert res.dropped_private == 1 and res.detections == []
    assert (fd.seen[m] == 0).all()                    # the detector never saw the private pixels
    assert (res.frame[m] == 0).all() and res.mask_fraction > 0


def test_pipeline_without_pose_masks_everything_when_privacy_is_on():
    masker = PrivacyMasker([FacadeMask("w", (0, 10), (10, 10))])
    fd = FakeDetector([Detection("person", 0.9, 0.4, 0.4, 0.6, 0.6)])
    res = VisionPipeline(fd, [], masker=masker).process(np.full((10, 10), 9, np.uint8), None, now=0)
    assert fd.seen is None and not res.frame.any() and res.detections == []
