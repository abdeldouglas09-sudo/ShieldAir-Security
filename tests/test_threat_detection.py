"""False-alarm controls, day / night / thermal thresholds, the fixed-camera weapon
profile and the router's human-review gate. No model, no OpenCV."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from shieldair.config import ConfigError, load_site
from shieldair.fleet.coverage import Station
from shieldair.fleet.orchestrator import FleetOrchestrator
from shieldair.flight.energy import DroneSpec
from shieldair.notifications.channels import MemoryChannel
from shieldair.notifications.router import AlertRouter, Route
from shieldair.privacy.airspace import Airspace, Zone, ZoneKind
from shieldair.service import CameraRunner, SecurityOperations, build_camera_pipeline, build_router
from shieldair.vision.conditions import DAY, NIGHT, THERMAL, ConditionSettings, LightingClassifier, per_condition
from shieldair.vision.detection import Detection, SecurityEvent, Severity
from shieldair.vision.pipeline import VisionPipeline
from shieldair.vision.profiles import (PerimeterIntrusionProfile, TrackConfirmer, WeaponProfile, build_profiles,
                                       weapon_labels)
from tests.conftest import make_fleet, rect, run

TEMPLATE = Path(__file__).resolve().parent.parent / "config" / "site_profile.yaml"


def det(label, xy=(50, 50), tid=1, conf=0.9, condition=DAY, box=(0.4, 0.4, 0.6, 0.6)):
    return Detection(label, conf, *box, track_id=tid, ground=xy, condition=condition)


# ── Multi-frame confirmation ──────────────────────────────────────────────────

def test_one_frame_blip_never_alerts_and_a_person_standing_still_is_one_event():
    p = PerimeterIntrusionProfile("yard", rect(0, 0, 100, 100), confirm_frames=3, confirm_s=1.0, repeat_s=30)
    assert p.evaluate([det("person")], now=0, hour=23) == []             # single false box: nothing
    blips = []
    for t in range(1, 30, 3):                                             # one frame every 3 s > gap_s
        blips += p.evaluate([det("person", tid=None)], now=t, hour=23)
    assert blips == []

    p = PerimeterIntrusionProfile("yard", rect(0, 0, 100, 100), confirm_frames=3, confirm_s=1.0, repeat_s=30)
    events = []
    for i in range(150):                                                  # 10 s at 15 fps
        events += p.evaluate([det("person")], now=i / 15, hour=23)
    assert len(events) == 1 and events[0].kind == "perimeter_intrusion"
    assert events[0].at == pytest.approx(1.0, abs=0.07)                  # after 1 s, not on frame 1
    for i in range(150, 15 * 45):                                         # still there at 45 s -> one repeat
        events += p.evaluate([det("person")], now=i / 15, hour=23)
    assert len(events) == 2


def test_a_new_person_alerts_at_once_and_a_returning_track_starts_over():
    p = PerimeterIntrusionProfile("yard", rect(0, 0, 100, 100), confirm_frames=2, confirm_s=0.0, repeat_s=60)
    assert p.evaluate([det("person", tid=1)], 0, 23) == []
    assert len(p.evaluate([det("person", tid=1)], 0.1, 23)) == 1
    assert p.evaluate([det("person", tid=1), det("person", tid=2)], 0.2, 23) == []      # 2 not confirmed yet
    evs = p.evaluate([det("person", tid=1), det("person", tid=2)], 0.3, 23)
    assert len(evs) == 1 and evs[0].count == 2 and evs[0].track_ids == [1, 2]          # newcomer: new event
    c = TrackConfirmer(frames=2, gap_s=1.0)
    assert not c.see("a", 0) and c.see("a", 0.5)
    assert not c.see("a", 5.0)                                            # gone > gap_s: counts again


def test_site_profiles_confirm_by_default_and_class_default_stays_immediate(frame):
    pts = [list(frame.to_latlon(*q)) for q in rect(0, 0, 100, 100)]
    (p,) = build_profiles([{"type": "perimeter", "name": "y", "polygon": pts}], frame)
    assert p.evaluate([det("person")], 0, 12) == []
    assert len(PerimeterIntrusionProfile("y", rect(0, 0, 100, 100)).evaluate([det("person")], 0, 12)) == 1


def test_router_cooldown_turns_repeats_into_one_alert():
    sink = MemoryChannel("ops")
    router = AlertRouter("site", [sink], [Route(["ops"], Severity.LOW)], cooldown_s=120)
    runner = CameraRunner(router)
    p = PerimeterIntrusionProfile("yard", rect(0, 0, 100, 100), confirm_frames=3, confirm_s=1.0, repeat_s=5)

    class R:            # stands in for a FrameResult
        def __init__(self, events):
            self.events, self.frame, self.mask_fraction = events, np.zeros((4, 4, 3), np.uint8), 0.0

    for i in range(15 * 60):                                              # a minute in the zone
        runner(i / 15, R(p.evaluate([det("person")], i / 15, 23)))
    assert len(router.alerts) == 1
    (al,) = router.alerts.values()
    assert al.occurrences > 1 and al.confidence == pytest.approx(0.9) and al.condition == DAY
    assert [e for e, _ in sink.sent].count("created") == 1


# ── Day / night / thermal ─────────────────────────────────────────────────────

def colour(h=64, w=64, v=120):
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = (v, 40, 200)
    img[:, w // 2:] = (30, v, 60)
    return img


def test_lighting_classifier_day_ir_dark_thermal_and_hysteresis():
    lc = LightingClassifier(hold_frames=3)
    assert lc.classify(colour()) == DAY
    ir = np.repeat(np.full((64, 64, 1), 140, np.uint8), 3, axis=2)       # Tapo night mode: grey in 3 channels
    assert [lc.classify(ir) for _ in range(3)] == [DAY, DAY, NIGHT]       # switches after hold_frames
    assert lc.classify(colour()) == NIGHT                                 # one bright frame does not flip back
    assert LightingClassifier().classify(colour(v=20) // 3) == NIGHT     # very dark colour video
    assert LightingClassifier().classify(colour(), sensor="thermal") == THERMAL
    assert LightingClassifier(fixed=NIGHT).classify(colour()) == NIGHT
    with pytest.raises(ValueError):
        LightingClassifier(fixed="dusk")


def test_per_condition_values():
    assert per_condition(0.4) == {DAY: 0.4, NIGHT: 0.4, THERMAL: 0.4}
    assert per_condition({"day": 0.5, "night": 0.3}) == {DAY: 0.5, NIGHT: 0.3, THERMAL: 0.5}
    with pytest.raises(ValueError):
        per_condition({"dusk": 0.3})


class Fake:
    def __init__(self, dets):
        self.dets = dets

    def detect(self, frame, sensor="rgb"):
        return [Detection(d.label, d.confidence, d.x1, d.y1, d.x2, d.y2, d.track_id) for d in self.dets]


def test_pipeline_switches_thresholds_with_the_condition():
    conds = {DAY: ConditionSettings(0.25, 0), NIGHT: ConditionSettings(0.35, 20), THERMAL: ConditionSettings(0.2, 0)}
    d = Detection("person", 0.3, 0.4, 0.4, 0.5, 0.6, 1)                   # 6 x 12 px on a 64 x 64 frame
    day = VisionPipeline(Fake([d]), [], conditions=conds, lighting=LightingClassifier(hold_frames=1))
    r = day.process(colour(), None, 0)
    assert r.condition == DAY and len(r.detections) == 1 and r.detections[0].condition == DAY
    ir = np.repeat(np.full((64, 64, 1), 140, np.uint8), 3, axis=2)
    r = day.process(ir, None, 1)
    assert r.condition == NIGHT and r.detections == []                    # 0.3 < night floor 0.35
    r = day.process(ir[:, :, 0], None, 2, sensor="thermal")
    assert r.condition == THERMAL and len(r.detections) == 1


def test_profile_confidence_per_condition():
    p = PerimeterIntrusionProfile("yard", rect(0, 0, 100, 100), min_confidence={"day": 0.6, "night": 0.4})
    assert p.evaluate([det("person", conf=0.5)], 0, 23) == []
    assert len(p.evaluate([det("person", conf=0.5, condition=NIGHT)], 1, 23)) == 1


def test_site_config_vision_section_and_camera_lighting():
    raw = yaml.safe_load(TEMPLATE.read_text())
    raw["vision"]["conditions"]["night"]["detector_conf"] = 0.4
    raw["cameras"][0]["lighting"] = "night"
    cfg = load_site(raw)
    assert cfg.conditions[NIGHT].detector_conf == 0.4 and cfg.conditions[DAY].detector_conf == 0.25
    assert cfg.lighting_for(cfg.camera("garage-tapo")).classify(colour()) == NIGHT
    for bad in ({"vision": {"conditions": {"dusk": {}}}}, {"vision": {"conditions": {"day": {"conf": 1}}}}):
        r = yaml.safe_load(TEMPLATE.read_text())
        r.update(bad)
        with pytest.raises(ConfigError, match="unknown keys"):
            load_site(r)
    r = yaml.safe_load(TEMPLATE.read_text())
    r["cameras"][0]["lighting"] = "dusk"
    with pytest.raises(ConfigError, match="lighting"):
        load_site(r)


# ── Weapon profile (fixed close cameras only) ─────────────────────────────────

PERSON_BOX = (0.3, 0.2, 0.5, 0.9)
GUN_BOX = (0.45, 0.5, 0.52, 0.56)            # at the person's hand


def test_weapon_needs_person_confirmation_and_is_review_required():
    w = WeaponProfile("door", ["entry"], ["handgun"], confirm_frames=3, confirm_s=0.2)
    person = det("person", box=PERSON_BOX)
    gun = det("weapon:handgun", tid=1_000_001, conf=0.8, box=GUN_BOX)
    lone_gun = det("weapon:handgun", tid=1_000_002, conf=0.8, box=(0.8, 0.0, 0.85, 0.05))
    out = []
    for i in range(6):
        out += w.evaluate([person, gun, lone_gun], i * 0.1)
    assert len(out) == 1
    e = out[0]
    assert e.kind == "possible_weapon" and e.severity is Severity.CRITICAL and e.review_required
    assert e.track_ids == [1_000_001] and "human review required" in e.message
    w2 = WeaponProfile("door", ["entry"], ["handgun"], confirm_frames=1)
    assert w2.evaluate([det("weapon:handgun", conf=0.5, box=GUN_BOX), person], 0) == []      # below 0.6
    assert w2.evaluate([det("weapon:knife", box=GUN_BOX), person], 0) == []                  # not listed


def test_weapon_profiles_only_for_listed_fixed_cameras_never_drones():
    cfg = load_site(TEMPLATE)
    assert not any(isinstance(p, WeaponProfile) for p in cfg.profiles)
    assert weapon_labels(build_profiles(cfg.profiles_raw, cfg.frame, camera="entry-tapo")) == \
        {"handgun", "long_gun", "knife"}
    assert weapon_labels(build_profiles(cfg.profiles_raw, cfg.frame, camera="garage-tapo")) == set()
    pipe = build_camera_pipeline(cfg, cfg.camera("entry-tapo"), Fake([]))
    assert "handgun" in pipe.label_map and pipe.label_map["handgun"] == "weapon:handgun"
    assert "handgun" not in build_camera_pipeline(cfg, cfg.camera("garage-tapo"), Fake([])).label_map

    r = yaml.safe_load(TEMPLATE.read_text())
    r["fleet"]["drones"] = [{"id": "sa-1", "type": "sim"}]
    ops = SecurityOperations(load_site(r), detector=Fake([]), channels=[MemoryChannel("log"),
                                                                         MemoryChannel("dispatch")])
    assert not any(isinstance(p, WeaponProfile) for pl in ops.pipelines.values() for p in pl.profiles)
    assert any(isinstance(p, WeaponProfile) for p in ops.camera_pipelines["entry-tapo"].profiles)


def test_weapon_profile_config_is_validated():
    r = yaml.safe_load(TEMPLATE.read_text())
    weapon = next(p for p in r["profiles"] if p["type"] == "weapon")
    weapon["cameras"] = ["nope"]
    with pytest.raises(ConfigError, match="no camera named"):
        load_site(r)
    r = yaml.safe_load(TEMPLATE.read_text())
    r["cameras"][1]["sensor"] = "thermal"
    with pytest.raises(ConfigError, match="thermal"):
        load_site(r)


def test_stock_pipeline_still_drops_weapon_like_classes():
    d = [Detection("handgun", 0.9, 0.1, 0.1, 0.2, 0.2), Detection("person", 0.9, 0.1, 0.1, 0.3, 0.9)]
    assert [x.label for x in VisionPipeline(Fake(d), []).process(colour(), None, 0).detections] == ["person"]
    got = VisionPipeline(Fake(d), [], extra_labels={"handgun"}).process(colour(), None, 0).detections
    assert sorted(x.label for x in got) == ["person", "weapon:handgun"]


# ── Human-review gate ─────────────────────────────────────────────────────────

def weapon_event():
    return SecurityEvent("possible_weapon", Severity.CRITICAL, "door", "possible handgun", confidence=0.8,
                         review_required=True)


def test_weapon_alert_reaches_dispatch_only_after_a_person_confirms():
    soc, dispatch = MemoryChannel("soc"), MemoryChannel("dispatch")
    router = AlertRouter("s", [soc, dispatch], [Route(["soc", "dispatch"], Severity.LOW)],
                         escalation_channels=["soc", "dispatch"], dispatch_channels=["dispatch"],
                         escalate_after_s=30)
    al = router.ingest(weapon_event(), 0)
    assert al.review == "pending" and [e for e, _ in soc.sent] == ["created"] and dispatch.sent == []
    assert soc.sent[0][1]["review"] == "pending"
    router.tick(31)                                                       # unacknowledged: nag reviewers only
    assert [e for e, _ in soc.sent] == ["created", "escalated"] and dispatch.sent == []
    router.confirm(al.id, "guard-7", 40)
    assert [e for e, _ in dispatch.sent] == ["confirmed"]
    assert dispatch.sent[0][1]["review"] == "confirmed" and dispatch.sent[0][1]["reviewed_by"] == "guard-7"

    al2 = router.ingest(SecurityEvent("possible_weapon", Severity.CRITICAL, "lot", "possible knife",
                                      review_required=True), 50)
    router.reject(al2.id, "guard-7", 55)
    assert al2.review == "rejected" and al2.status.value == "resolved"
    assert all(p["id"] != al2.id for _, p in dispatch.sent)
    normal = router.ingest(SecurityEvent("perimeter_intrusion", Severity.HIGH, "yard", "x"), 60)
    assert normal.review == "none" and dispatch.sent[-1][1]["id"] == normal.id        # no gate for the rest


def test_site_dispatch_channels_are_wired_and_checked():
    r = yaml.safe_load(TEMPLATE.read_text())
    r["notifications"]["dispatch_channels"] = ["dispatch"]
    router = build_router(load_site(r), [MemoryChannel("log"), MemoryChannel("dispatch")])
    assert router.dispatch_channels == ["dispatch"]
    r["notifications"]["dispatch_channels"] = ["pager"]
    with pytest.raises(ConfigError, match="dispatch_channels"):
        load_site(r)


# ── Drone verifies from legal airspace ────────────────────────────────────────

def test_drone_observes_an_off_corridor_alert_from_the_corridor(frame):
    corridor = Zone("band", ZoneKind.CORRIDOR, rect(-300, 100, 300, 300))
    air = Airspace(geofence=rect(-500, -500, 500, 500), zones=[corridor], min_alt_m=20, max_alt_m=120,
                   corridor_required=True)
    spec = DroneSpec(cruise_speed_ms=10, patrol_alt_m=40, endurance_min=26, charge_min=30)
    vehicles = make_fleet(frame, air, 3, spec=spec)
    st = [Station("s0", [(-100, 200), (100, 200)])]
    orch = FleetOrchestrator(vehicles, st, air, frame, spec, homes={k: (0, 150) for k in vehicles},
                             investigate_hold_s=30)
    t = run(orch, vehicles, 0, 200)
    gate = (0, 60)                                                        # outside the corridor
    sent = orch.investigate(gate, t, 14.0, reason="possible_weapon at door")
    assert sent is not None
    s = orch.slots[sent]
    assert s.investigate == gate and s.observe is not None and not air.check_point(s.observe, 40)
    assert s.observe[1] >= 100                                            # holds inside the corridor
