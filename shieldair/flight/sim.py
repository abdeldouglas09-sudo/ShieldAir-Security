"""Deterministic stepped multicopter simulator implementing Vehicle.

No threads and no wall clock: the caller advances time with step(dt), so fleet
and mission tests are exact and fast. start() can still run a background
thread for demos. Behaves like ArduCopter where safety logic cares:

  * GUIDED flies to the commanded point; RTL climbs, flies home and lands;
    LAND descends in place; BRAKE stops.
  * Pilot modes (LOITER, ALT_HOLD, ...) hold position and ignore commands.
  * Onboard battery failsafe (BATT_FS_LOW_ACT=RTL, BATT_FS_CRT_ACT=LAND).
  * Battery recharges (pack swap / charging pad) while disarmed.
  * set_link(False) simulates link loss: telemetry disconnected, commands fail.
"""

from __future__ import annotations

import math
import threading

from ..geo import LocalFrame, dist
from .vehicle import OUR_SOURCE, PILOT_MODES, Telemetry, Vehicle

_NAV_MODES = {"GUIDED", "RTL", "SMART_RTL", "LAND"}


class SimVehicle(Vehicle):
    kind = "sim"

    CLIMB_MS = 3.0
    DESCEND_MS = 1.5
    RTL_ALT_M = 30.0
    # Onboard failsafe below ShieldAir's return level (see energy.ardupilot_battery_params).
    BATT_LOW_PCT = 18.0
    BATT_CRT_PCT = 6.0

    def __init__(self, home_lat: float, home_lon: float, *, sysid: int | None = None,
                 drain_pct_per_min: float = 3.0, charge_pct_per_min: float = 4.0,
                 cruise_ms: float = 10.0, battery_pct: float = 100.0):
        self.frame = LocalFrame(home_lat, home_lon)
        self.drain_pct_per_min = drain_pct_per_min
        self.charge_pct_per_min = charge_pct_per_min
        self._lock = threading.RLock()
        self._pos = (0.0, 0.0)
        self._t = Telemetry(
            connected=True, lat=home_lat, lon=home_lon, battery_pct=battery_pct, voltage_v=25.2,
            gps_fix=3, gps_sats=16, mode="STABILIZE", home_lat=home_lat, home_lon=home_lon,
            sysid=sysid, link_ok=True, heartbeat_age_s=0.0, mode_source=OUR_SOURCE, landed=True,
        )
        self._target: tuple[float, float, float] | None = None   # (x, y, alt)
        self._speed = cruise_ms
        self._batt_fs = 0
        self._link = True
        self.relay_log: list[tuple[int, bool]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Optional real-time loop for demos (tests call step() directly)."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="sim-drone", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        while not self._stop.wait(0.1):
            self.step(0.1)

    # ── Test helpers ──────────────────────────────────────────────────────────

    def set_link(self, up: bool) -> None:
        self._link = up

    def pilot_set_mode(self, mode: str) -> None:
        """The pilot flips the RC mode switch."""
        self._apply_mode(mode, source="external")

    def set_battery(self, pct: float) -> None:
        with self._lock:
            self._t.battery_pct = pct

    @property
    def xy(self) -> tuple[float, float]:
        return self._pos

    # ── Vehicle interface ─────────────────────────────────────────────────────

    def telemetry(self) -> Telemetry:
        with self._lock:
            t = Telemetry(**self._t.to_dict())
        t.connected = t.link_ok = self._link
        return t

    def _apply_mode(self, mode: str, source: str) -> None:
        with self._lock:
            t = self._t
            t.mode = mode.upper()
            if t.mode in ("RTL", "SMART_RTL"):
                self._target = (0.0, 0.0, max(t.rel_alt_m, self.RTL_ALT_M))
            elif t.mode == "LAND":
                self._target = (self._pos[0], self._pos[1], 0.0)
            elif t.mode != "GUIDED":
                self._target = None
            t.mode_source = source
            t.rc_override = source == "external" and t.mode in PILOT_MODES

    def set_mode(self, mode: str) -> bool:
        if not self._link:
            return False
        self._apply_mode(mode, OUR_SOURCE)
        return True

    def arm(self) -> bool:
        if not self._link:
            return False
        with self._lock:
            if (self._t.battery_pct or 0) <= self.BATT_CRT_PCT:
                return False
            self._t.armed = True
            self._batt_fs = 0
        return True

    def disarm(self, force: bool = False) -> bool:
        if not self._link:
            return False
        with self._lock:
            if self._t.rel_alt_m > 0.5 and not force:
                return False
            self._t.armed = False
            self._target = None
        return True

    def takeoff(self, alt_m: float) -> bool:
        if not self._link:
            return False
        with self._lock:
            if not self._t.armed or self._t.mode != "GUIDED":
                return False
            self._target = (self._pos[0], self._pos[1], alt_m)
        return True

    def goto(self, lat: float, lon: float, alt_m: float) -> bool:
        if not self._link:
            return False
        with self._lock:
            if not self._t.armed or self._t.mode != "GUIDED":
                return False
            x, y = self.frame.to_xy(lat, lon)
            self._target = (x, y, alt_m)
        return True

    def set_speed(self, speed_ms: float) -> bool:
        if not self._link:
            return False
        self._speed = max(0.5, speed_ms)
        return True

    def look_at(self, lat: float, lon: float) -> bool:
        if not self._link:
            return False
        x, y = self.frame.to_xy(lat, lon)
        with self._lock:
            self._t.heading_deg = (math.degrees(math.atan2(x - self._pos[0], y - self._pos[1])) + 360) % 360
        return True

    def hold(self) -> bool:
        return self.set_mode("BRAKE")

    def set_relay(self, relay: int, on: bool) -> bool:
        if not self._link:
            return False
        self.relay_log.append((relay, on))
        return True

    def link_health(self) -> dict:
        return {"transport": "sim", "link_ok": self._link}

    # ── Physics ───────────────────────────────────────────────────────────────

    def _battery_failsafe(self, t: Telemetry) -> None:
        pct = t.battery_pct or 0.0
        if pct <= self.BATT_CRT_PCT and self._batt_fs < 2:
            self._batt_fs = 2
            self._apply_mode("LAND", "external")
        elif pct <= self.BATT_LOW_PCT and self._batt_fs < 1:
            self._batt_fs = 1
            if t.mode != "LAND":
                self._apply_mode("RTL", "external")

    def step(self, dt: float) -> None:
        with self._lock:
            t = self._t
            if not t.armed:
                t.groundspeed_ms = 0.0
                t.landed = True
                t.battery_pct = min(100.0, (t.battery_pct or 0) + self.charge_pct_per_min * dt / 60)
                return
            t.battery_pct = max(0.0, (t.battery_pct or 0) - self.drain_pct_per_min * dt / 60)
            t.landed = t.rel_alt_m <= 0.05
            if t.rel_alt_m > 0.5:
                self._battery_failsafe(t)
            if self._target is None or t.mode not in _NAV_MODES:
                t.groundspeed_ms = 0.0
                return
            tx, ty, talt = self._target
            landing = t.mode in ("RTL", "SMART_RTL", "LAND")
            d = dist(self._pos, (tx, ty))
            if t.rel_alt_m > 2.0 and d > 0.01:
                move = min(d, self._speed * dt)
                k = move / d
                self._pos = (self._pos[0] + (tx - self._pos[0]) * k, self._pos[1] + (ty - self._pos[1]) * k)
                t.heading_deg = (math.degrees(math.atan2(tx - self._pos[0], ty - self._pos[1])) + 360) % 360 \
                    if d - move > 0.01 else t.heading_deg
                t.groundspeed_ms = move / dt
                d -= move
            else:
                t.groundspeed_ms = 0.0
            arrived = d < 1.0
            if landing and arrived:
                talt = 0.0
            dz = talt - t.rel_alt_m
            rate = self.CLIMB_MS if dz > 0 else self.DESCEND_MS
            t.rel_alt_m += math.copysign(min(abs(dz), rate * dt), dz)
            t.lat, t.lon = self.frame.to_latlon(*self._pos)
            if landing and arrived and t.rel_alt_m <= 0.05:
                t.rel_alt_m = 0.0
                t.armed = False
                t.landed = True
                self._target = None   # ArduPilot stays in RTL/LAND after touchdown
