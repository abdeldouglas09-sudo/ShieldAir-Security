import re
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parent.parent / "shieldair"


def test_mavlink_driver_imports_and_starts_disconnected():
    pytest.importorskip("pymavlink")
    from shieldair.flight.mavlink import MavlinkVehicle, signing_key
    from shieldair.flight.vehicle import Vehicle

    assert len(signing_key("passphrase")) == 32
    assert signing_key("ab" * 32) == bytes.fromhex("ab" * 32)
    v = MavlinkVehicle("udpin:127.0.0.1:0", target_sysid=3)
    assert isinstance(v, Vehicle)
    t = v.telemetry()
    assert not t.connected and not t.link_ok
    assert v.goto(30, -97, 40) is False            # no link: refused, never raises
    assert v.link_health()["target_sysid"] == 3


def test_security_package_is_isolated_from_agricultural_logic():
    """ShieldAir reuses AgriShield's flight foundations by porting them, never by
    importing agrishield, and carries no hog / herding / crop logic."""
    banned = re.compile(r"^\s*(from|import)\s+agrishield|\b(hogs?|herd|herding|sounder|crops?|livestock|farms?)\b",
                        re.IGNORECASE)
    hits = []
    for path in PKG.rglob("*.py"):
        for no, line in enumerate(path.read_text().splitlines(), 1):
            if banned.search(line):
                hits.append(f"{path.relative_to(PKG)}:{no}: {line.strip()}")
    assert hits == []


def test_packages_do_not_import_upwards():
    """flight / privacy / vision / notifications stay independent of fleet and service."""
    rules = {"flight": ("fleet", "service", "notifications", "vision"),
             "privacy": ("fleet", "service", "notifications", "vision", "flight"),
             "vision": ("fleet", "service", "notifications", "flight"),
             "notifications": ("fleet", "service", "flight"),
             "fleet": ("service", "notifications", "vision")}
    bad = []
    for pkg, forbidden in rules.items():
        for path in (PKG / pkg).rglob("*.py"):
            src = path.read_text()
            for f in forbidden:
                if re.search(rf"from \.\.{f}\b|import shieldair\.{f}\b|from shieldair\.{f}\b", src):
                    bad.append(f"{pkg}/{path.name} imports {f}")
    assert bad == []
