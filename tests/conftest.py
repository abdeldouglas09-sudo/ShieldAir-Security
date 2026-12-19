from __future__ import annotations

import os

import pytest

from shieldair.flight.energy import DroneSpec
from shieldair.flight.guard import GuardedVehicle
from shieldair.flight.sim import SimVehicle
from shieldair.geo import LocalFrame
from shieldair.privacy.airspace import Airspace, Zone

ORIGIN = (30.2672, -97.7431)


def rect(x1, y1, x2, y2):
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


@pytest.fixture
def frame() -> LocalFrame:
    return LocalFrame(*ORIGIN)


@pytest.fixture
def open_airspace() -> Airspace:
    return Airspace(geofence=rect(-500, -500, 500, 500), min_alt_m=20, max_alt_m=120)


@pytest.fixture
def spec() -> DroneSpec:
    return DroneSpec(cruise_speed_ms=10, patrol_alt_m=40, endurance_min=26, charge_min=30)


def make_fleet(frame: LocalFrame, airspace: Airspace, n: int, *, drain=100 / 30, charge=None, spec=None,
               hour=14.0):
    spec = spec or DroneSpec()
    charge = charge if charge is not None else (spec.launch_min_pct - spec.return_pct) / spec.charge_min
    out = {}
    for i in range(n):
        sim = SimVehicle(*ORIGIN, sysid=i + 1, drain_pct_per_min=drain, charge_pct_per_min=charge,
                         cruise_ms=spec.cruise_speed_ms)
        out[f"d{i + 1}"] = GuardedVehicle(sim, airspace, frame, local_hour=lambda: hour)
    return out


def run(orch, vehicles, start: float, seconds: float, dt: float = 1.0, hour: float = 14.0, each=None):
    t = start
    while t < start + seconds:
        for v in vehicles.values():
            v.step(dt)
        t += dt
        orch.step(t, hour)
        if each is not None:
            each(t)
    return t


__all__ = ["ORIGIN", "Zone", "make_fleet", "rect", "run"]


def pytest_sessionfinish(session, exitstatus):
    """CI sets SHIELDAIR_NO_SKIPS=1: a skipped test (OpenCV or pymavlink missing) fails the run
    instead of passing silently."""
    if not os.environ.get("SHIELDAIR_NO_SKIPS"):
        return
    rep = session.config.pluginmanager.get_plugin("terminalreporter")
    skipped = rep.stats.get("skipped", []) if rep is not None else []
    if skipped:
        rep.write_line(f"SHIELDAIR_NO_SKIPS: {len(skipped)} test(s) skipped; install requirements.txt and "
                       "opencv-python-headless", red=True)
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
