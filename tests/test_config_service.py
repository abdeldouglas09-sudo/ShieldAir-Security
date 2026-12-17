import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from shieldair.__main__ import main
from shieldair.config import ConfigError, load_site
from shieldair.notifications.channels import MemoryChannel
from shieldair.privacy.airspace import ZoneKind
from shieldair.privacy.masking import CameraPose
from shieldair.service import SecurityOperations, build_stations, build_vehicles
from shieldair.vision.detection import Detection, Severity

CONFIGS = Path(__file__).resolve().parent.parent / "config" / "examples"


@pytest.mark.parametrize("name", ["apartment", "warehouse", "event"])
def test_example_configs_load(name):
    cfg = load_site(CONFIGS / f"{name}.yaml")
    assert cfg.site_type == name and cfg.drones and cfg.profiles


def test_site_type_defaults():
    apt = load_site(CONFIGS / "apartment.yaml")
    assert apt.airspace.corridor_required and apt.max_speed_ms == 8 and apt.masker is not None
    wh = load_site(CONFIGS / "warehouse.yaml")
    assert not wh.airspace.corridor_required and len(wh.drones) == 8


def test_event_crowd_zones_become_no_fly():
    cfg = load_site(CONFIGS / "event.yaml")
    crowd = [z for z in cfg.airspace.zones if z.name.startswith("crowd:")]
    assert {z.name for z in crowd} == {"crowd:main-stage-pit", "crowd:north-gate"}
    assert all(z.kind is ZoneKind.NO_FLY and z.standoff_m == 15 for z in crowd)
    stations = build_stations(cfg, 14.0)
    assert stations and all(not cfg.airspace.check_point(p, cfg.spec.patrol_alt_m) for s in stations for p in s.loop)


def raw(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


def test_apartment_requires_facades():
    r = raw("apartment")
    r["privacy"]["facades"] = []
    with pytest.raises(ConfigError, match="facades"):
        load_site(r)
    r["privacy"]["allow_no_facades"] = True
    assert load_site(r).masker is None


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r["fleet"]["drones"].append(copy.deepcopy(r["fleet"]["drones"][0])), "duplicate"),
    (lambda r: r["fleet"]["drones"][1].update(target_sysid=1), "sysid"),
    (lambda r: r["fleet"]["drones"][0].update(connection=""), "connection"),
    (lambda r: r["site"].update(type="farm"), "site.type"),
    (lambda r: r["fleet"]["spec"].update(hog_speed=3), "unknown keys"),
    (lambda r: r["site"].update(boundary=[[0, 0], [1, 1]]), "polygon"),
])
def test_invalid_configs_rejected(mutate, match):
    r = raw("warehouse")
    mutate(r)
    with pytest.raises(ConfigError, match=match):
        load_site(r)


def test_signing_secret_comes_from_environment(monkeypatch):
    cfg = load_site(CONFIGS / "warehouse.yaml")
    d = cfg.drones[0]
    monkeypatch.delenv(d.signing_key_env, raising=False)
    with pytest.raises(ConfigError):
        d.signing_key()
    monkeypatch.setenv(d.signing_key_env, "correct horse battery staple")
    assert d.signing_key() == "correct horse battery staple"


def test_n_drone_fleet_from_config_is_not_capped_at_four():
    r = raw("event")
    r["fleet"]["drones"] = [{"id": f"ev-{i}", "type": "sim"} for i in range(40)]
    cfg = load_site(r)
    assert len(build_vehicles(cfg)) == 40
    assert len(build_stations(cfg, 14.0)) > 4


def test_cli_check_plan_sim(capsys):
    assert main(["check", str(CONFIGS / "warehouse.yaml")]) == 0
    assert main(["plan", str(CONFIGS / "apartment.yaml"), "--hours", "2"]) == 0
    assert "coverage" in capsys.readouterr().out
    assert main(["sim", str(CONFIGS / "apartment.yaml"), "--minutes", "30"]) == 0
    assert main(["sim", str(CONFIGS / "warehouse.yaml")]) == 2       # real drones: no sim


class ScriptedDetector:
    def __init__(self):
        self.next = []

    def detect(self, frame, sensor="rgb"):
        return self.next


def test_end_to_end_frame_to_alert_and_external_report():
    cfg = load_site(CONFIGS / "warehouse.yaml")
    r = raw("warehouse")
    r["fleet"]["drones"] = [{"id": f"wh-{i}", "type": "sim"} for i in range(5)]
    cfg = load_site(r)
    sink = MemoryChannel("ops")
    det = ScriptedDetector()
    vehicles = build_vehicles(cfg, local_hour=lambda: 23.0)
    ops = SecurityOperations(cfg, vehicles=vehicles, detector=det, channels=[sink])

    t = 0.0
    for _ in range(200):
        for v in vehicles.values():
            v.step(1.0)
        t += 1
        ops.step(t, hour=23.0)
    pose = CameraPose(0, 0, 40, 0, 90)
    det.next = [Detection("person", 0.9, 0.45, 0.45, 0.55, 0.5, track_id=3)]   # inside the fence at night
    # Site profiles confirm an intrusion over 3 frames / 1 s before alerting.
    for dt in (0.0, 0.5):
        assert ops.on_frame("wh-1", np.zeros((90, 160, 3), np.uint8), pose, t + dt, hour=23.0).events == []
    t += 1.0
    res = ops.on_frame("wh-1", np.zeros((90, 160, 3), np.uint8), pose, t, hour=23.0)
    assert any(e.kind == "perimeter_intrusion" for e in res.events)
    created = [p for e, p in sink.sent if e == "created"]
    assert created and created[0]["kind"] == "perimeter_intrusion" and created[0]["lat"] is not None
    assert created[0]["drone_id"] == "wh-1"

    sent = ops.report_external((100, 100), "access_forced", Severity.HIGH, "gate 3 forced", t, hour=23.0)
    assert sent is not None and ops.fleet.slots[sent].investigate == (100, 100)


def test_fleet_problems_become_alerts():
    r = raw("event")
    r["fleet"]["drones"] = [{"id": f"ev-{i}", "type": "sim"} for i in range(4)]
    cfg = load_site(r)
    sink = MemoryChannel("ops")
    vehicles = build_vehicles(cfg, local_hour=lambda: 14.0)
    ops = SecurityOperations(cfg, vehicles=vehicles, channels=[sink])
    t = 0.0
    for _ in range(120):
        for v in vehicles.values():
            v.step(1.0)
        t += 1
        ops.step(t, hour=14.0)
    holder = next(s for s in ops.fleet.slots.values() if s.state in ("transit", "on_station"))
    vehicles[holder.id].set_link(False)
    ops.step(t + 1, hour=14.0)
    assert any(p["kind"] == "fleet_link_lost" and p["source"] == "fleet" for _, p in sink.sent)
