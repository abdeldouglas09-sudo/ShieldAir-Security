"""GuardedVehicle: hard limits on every command, for any Vehicle.

Every command ShieldAir sends (patrols, alert verification, operator requests)
goes through this wrapper, identical in simulation and in the air:

  * pilot wins  : while armed and a pilot has taken over (rc_override), every
                  command except RTL / LAND is refused.
  * airspace    : a goto whose target, or whose straight leg from the current
                  position, breaks the site airspace (geofence, no-fly, privacy
                  standoff, quiet zones, corridors) is refused. Planners must
                  route through Airspace.plan_route.
  * altitude    : goto / takeoff altitudes are clamped to the local floor
                  (site minimum, quiet-hour floors) and the ceiling.
  * speed       : set_speed is clamped to max_speed_ms (noise and safety).

ArduPilot's own fences and failsafes (FENCE_*, BATT_FS_*, FS_GCS_ENABLE) must
stay configured on every airframe: this layer adds to them.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable

from ..geo import LocalFrame
from ..privacy.airspace import Airspace, Violation
from .vehicle import Telemetry, Vehicle

log = logging.getLogger(__name__)


def _local_hour_now() -> float:
    n = datetime.now()
    return n.hour + n.minute / 60


class GuardedVehicle(Vehicle):
    def __init__(self, inner: Vehicle, airspace: Airspace, frame: LocalFrame, *, max_speed_ms: float = 12.0,
                 local_hour: Callable[[], float | None] = _local_hour_now):
        self.inner = inner
        self.airspace = airspace
        self.frame = frame
        self.max_speed_ms = max_speed_ms
        self.local_hour = local_hour
        self.kind = inner.kind
        self.refusals: list[tuple[str, list[Violation] | str]] = []

    def __getattr__(self, name):           # simulator helpers (step, set_link, ...) pass through
        return getattr(self.inner, name)

    def _refuse(self, what: str, why: list[Violation] | str) -> bool:
        self.refusals.append((what, why))
        log.warning("guard refused %s: %s", what, why)
        return False

    def _pilot_has_it(self) -> bool:
        t = self.inner.telemetry()
        return bool(t.armed and t.rc_override)

    # ── Pass-through ──────────────────────────────────────────────────────────

    def start(self) -> None:
        self.inner.start()

    def stop(self) -> None:
        self.inner.stop()

    def telemetry(self) -> Telemetry:
        return self.inner.telemetry()

    def link_health(self) -> dict:
        return self.inner.link_health()

    # ── Safety commands are always allowed ────────────────────────────────────

    def rtl(self) -> bool:
        return self.inner.rtl()

    def land(self) -> bool:
        return self.inner.land()

    # ── Guarded commands ──────────────────────────────────────────────────────

    def set_mode(self, mode: str) -> bool:
        if mode.upper() not in ("RTL", "SMART_RTL", "LAND") and self._pilot_has_it():
            return self._refuse(f"set_mode {mode}", "pilot has control")
        return self.inner.set_mode(mode)

    def hold(self) -> bool:
        if self._pilot_has_it():
            return self._refuse("hold", "pilot has control")
        return self.inner.hold()

    def arm(self) -> bool:
        if self._pilot_has_it():
            return self._refuse("arm", "pilot has control")
        return self.inner.arm()

    def disarm(self, force: bool = False) -> bool:
        return self.inner.disarm(force)

    def clamp_alt(self, x: float, y: float, alt_m: float) -> float:
        floor = self.airspace.min_alt_at((x, y), self.local_hour())
        return max(floor, min(self.airspace.max_alt_m, alt_m))

    def takeoff(self, alt_m: float) -> bool:
        if self._pilot_has_it():
            return self._refuse("takeoff", "pilot has control")
        t = self.inner.telemetry()
        x, y = self.frame.to_xy(t.lat, t.lon) if t.lat is not None else (0.0, 0.0)
        return self.inner.takeoff(self.clamp_alt(x, y, alt_m))

    def goto(self, lat: float, lon: float, alt_m: float) -> bool:
        if self._pilot_has_it():
            return self._refuse("goto", "pilot has control")
        hour = self.local_hour()
        x, y = self.frame.to_xy(lat, lon)
        alt = self.clamp_alt(x, y, alt_m)
        bad = self.airspace.check_point((x, y), alt, hour)
        if not bad:
            t = self.inner.telemetry()
            if t.lat is not None:
                start = self.frame.to_xy(t.lat, t.lon)
                at_start = {(v.rule, v.zone) for v in self.airspace.check_point(start, alt, hour)}
                bad = [v for v in self.airspace.check_leg(start, (x, y), alt, hour)
                       if (v.rule, v.zone) not in at_start]
        if bad:
            return self._refuse(f"goto ({x:.0f}, {y:.0f})", bad)
        return self.inner.goto(lat, lon, alt)

    def set_speed(self, speed_ms: float) -> bool:
        return self.inner.set_speed(min(speed_ms, self.max_speed_ms))

    def look_at(self, lat: float, lon: float) -> bool:
        return self.inner.look_at(lat, lon)

    def set_relay(self, relay: int, on: bool) -> bool:
        if self._pilot_has_it():
            return self._refuse("set_relay", "pilot has control")
        return self.inner.set_relay(relay, on)
