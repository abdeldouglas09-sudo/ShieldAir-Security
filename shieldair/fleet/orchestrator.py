"""Live fleet control loop for N drones.

Call `step(now, hour)` every second or so; it never blocks, so the same loop
drives the stepped simulator in tests and real ArduPilot drones over MAVLink.
Every vehicle should be a GuardedVehicle so airspace and pilot rules hold
whatever this module asks for.

Per-drone states:

    ground         landed / charging; ready when launch_blockers() is empty
    launching      GUIDED + arm + takeoff, climbing to patrol altitude
    transit        flying a planned (corridor-aware) route to a station or a look point
    on_station     patrolling its station loop
    investigating  holding over an alert location so the team gets eyes on it
    returning      flying the planned route home, then LAND
    pilot          a pilot took over: never commanded again until disarmed
    lost           no telemetry; ArduPilot's own GCS failsafe brings it home
    fault          launch refused by the autopilot; left alone until clear_fault()

Rules, in priority order: the pilot always wins; battery and link loss beat
coverage; continuous coverage of higher-priority stations beats lower ones;
every station is relieved before its drone leaves when a relief is available.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Callable

from ..flight import energy
from ..flight.energy import DroneSpec
from ..flight.vehicle import OUR_SOURCE, RECOVERY_MODES, Vehicle
from ..geo import XY, LocalFrame, dist
from ..privacy.airspace import Airspace
from .coverage import Station
from .rotation import DroneReadiness, pick_relief

log = logging.getLogger(__name__)

ARRIVE_M = 6.0
GOTO_RESEND_S = 2.0
MAX_GOTO_FAILURES = 3
LAUNCH_TIMEOUT_S = 90.0
AIRBORNE = {"launching", "transit", "on_station", "investigating", "returning"}


@dataclass
class Slot:
    id: str
    vehicle: Vehicle
    home: XY
    state: str = "ground"
    station: str | None = None
    relieving: str | None = None          # slot id this drone is replacing
    relief: str | None = None             # slot id coming to replace this one
    relief_wanted: bool = False           # battery reached the call-relief level
    early_handoff_pct: float | None = None  # first-sortie stagger (see _assign)
    route: list[XY] = field(default_factory=list)
    purpose: str = ""                     # what the route leads to: station | investigate | home
    patrol_idx: int = 0
    patrol_dir: int = 1
    last_goto: float = -1e9
    goto_failures: int = 0
    since: float = 0.0
    flight_s: float = 0.0
    last_step: float | None = None
    investigate: XY | None = None
    observe: XY | None = None
    investigate_until: float | None = None
    resume_station: str | None = None
    note: str = ""

    def to_dict(self) -> dict:
        return {"id": self.id, "state": self.state, "station": self.station, "relieving": self.relieving,
                "relief": self.relief, "purpose": self.purpose, "flight_s": round(self.flight_s), "note": self.note}


class FleetOrchestrator:
    def __init__(self, vehicles: dict[str, Vehicle], stations: list[Station], airspace: Airspace,
                 frame: LocalFrame, spec: DroneSpec, *, homes: dict[str, XY] | None = None,
                 overlap_s: float = 60.0, investigate_hold_s: float = 120.0,
                 on_event: Callable[[dict], None] | None = None):
        if not vehicles:
            raise ValueError("fleet needs at least one drone")
        self.frame = frame
        self.airspace = airspace
        self.spec = spec
        self.stations = sorted(stations, key=lambda s: s.priority)
        self.overlap_s = overlap_s
        self.investigate_hold_s = investigate_hold_s
        self.on_event = on_event
        homes = homes or {}
        self.slots = {i: Slot(i, v, homes.get(i, (0.0, 0.0))) for i, v in vehicles.items()}
        self.events: list[dict] = []
        self._cold_start = True

    # ── Public API ────────────────────────────────────────────────────────────

    def status(self) -> dict:
        return {"drones": [s.to_dict() for s in self.slots.values()],
                "stations": {st.name: self._holder(st.name) for st in self.stations},
                "uncovered": self.uncovered()}

    def uncovered(self) -> list[str]:
        return [st.name for st in self.stations if self._holder(st.name) is None]

    def clear_fault(self, drone_id: str) -> None:
        s = self.slots[drone_id]
        if s.state == "fault":
            self._set(s, "ground", 0.0, "fault cleared")

    def investigate(self, point: XY, now: float, hour: float | None = None, reason: str = "") -> str | None:
        """Send the best drone to look at `point`. Returns its id, or None."""
        best, best_cost = None, float("inf")
        for s in self.slots.values():
            t = s.vehicle.telemetry()
            if not t.connected:
                continue
            if s.state in ("on_station", "transit") and s.purpose in ("station", "investigate"):
                pos = self._pos(s)
                th = self._thresholds(s, pos, point)
                if (energy.battery_pct(t.battery_pct, t.voltage_v, self.spec) or 0) < th.call_relief_pct + 10:
                    continue
                cost = dist(pos, point)
            elif s.state == "ground" and self._ready(s):
                cost = dist(s.home, point) + 300.0     # launching costs time; prefer airborne drones
            else:
                continue
            if cost < best_cost:
                best, best_cost = s, cost
        if best is None:
            self._emit("investigate_unavailable", "medium", None, f"no drone available to verify {reason}".strip())
            return None
        alt = self.spec.patrol_alt_m
        start = self._pos(best) if best.state != "ground" else best.home
        target = point if not self.airspace.check_point(point, alt, hour) else \
            self.observation_point(point, start, alt, hour)
        route = self.airspace.plan_route(start, target, alt, hour) if target is not None else None
        if route is None:
            self._emit("investigate_blocked", "medium", best.id, "alert location not reachable within airspace rules")
            return None
        best.investigate = point            # what the camera looks at
        best.observe = target               # where the drone holds (== point when that is legal airspace)
        best.investigate_until = None
        best.resume_station = best.station
        if best.state == "ground":
            best.station = None
            self._launch(best, now, purpose="investigate")
        else:
            best.station = None
            self._release_relief(best)
            self._fly(best, route, "investigate", now)
        self._emit("investigating", "info", best.id, f"verifying {reason}".strip())
        return best.id

    def observation_point(self, point: XY, start: XY, alt_m: float, hour: float | None = None,
                          max_range_m: float = 150.0) -> XY | None:
        """Nearest legal hold point from which to watch `point` when the point itself is not legal
        airspace (outside the corridors, over a privacy or no-fly zone). Rings of 16 bearings every
        5 m out to max_range_m; the drone holds there at patrol altitude and points its camera."""
        r = 5.0
        while r <= max_range_m:
            for k in range(16):
                a = 2 * math.pi * k / 16
                q = (point[0] + r * math.cos(a), point[1] + r * math.sin(a))
                if not self.airspace.check_point(q, alt_m, hour) and \
                        self.airspace.plan_route(start, q, alt_m, hour) is not None:
                    return q
            r += 5.0
        return None

    def step(self, now: float, hour: float | None = None) -> None:
        for s in self.slots.values():
            self._update(s, now, hour)
        self._assign(now, hour)
        if not self.uncovered():
            self._cold_start = False

    # ── Per-drone state machine ───────────────────────────────────────────────

    def _update(self, s: Slot, now: float, hour: float | None) -> None:
        t = s.vehicle.telemetry()
        if s.last_step is not None and t.armed:
            s.flight_s += max(0.0, now - s.last_step)
        s.last_step = now

        if not t.connected:
            if s.state in AIRBORNE or s.state == "pilot":
                self._release(s)
                s.station = None
                self._set(s, "lost", now, "telemetry lost; autopilot failsafe in charge")
                self._emit("link_lost", "high", s.id, "drone link lost; ArduPilot failsafe will return it")
            return
        if s.state == "lost":
            if t.armed and not t.landed:
                self._go_home(s, now, hour)
            else:
                self._set(s, "ground", now, "link restored on the ground")
            return

        if t.armed and t.rc_override:
            if s.state != "pilot":
                self._release(s)
                s.station = None
                self._set(s, "pilot", now, f"pilot took over in {t.mode}")
                self._emit("pilot_takeover", "medium", s.id, f"pilot has control ({t.mode})")
            return
        if s.state == "pilot":
            if not t.armed:
                self._set(s, "ground", now, "pilot landed")
            return

        if s.state in AIRBORNE and t.mode in RECOVERY_MODES and t.mode_source != OUR_SOURCE \
                and (s.state != "returning" or s.route):
            # The autopilot (battery / fence failsafe) or the pilot's RTL switch is
            # bringing it down: stop commanding it and let it land.
            was_returning = s.state == "returning"
            self._release(s)
            s.station = None
            s.route, s.purpose = [], "home"
            self._set(s, "returning", now, f"autopilot {t.mode}")
            if not was_returning:
                self._emit("autopilot_failsafe", "high", s.id, f"autopilot switched to {t.mode}")
        if s.state in AIRBORNE and not t.armed and t.landed is not False:
            self._release(s)
            self._set(s, "ground", now, "landed")
            return

        if s.state == "ground":
            return
        if s.state == "launching":
            if t.rel_alt_m >= self.spec.patrol_alt_m * 0.8 or t.rel_alt_m >= self.airspace.min_alt_m:
                target = self._launch_target(s)
                route = self.airspace.plan_route(self._pos(s), target, self.spec.patrol_alt_m, hour) if target else None
                if route is None:
                    self._emit("route_blocked", "medium", s.id, "no legal route to its station")
                    self._go_home(s, now, hour)
                else:
                    self._fly(s, route, s.purpose, now)
            elif now - s.since > LAUNCH_TIMEOUT_S:
                self._emit("launch_timeout", "medium", s.id, "did not reach patrol altitude")
                self._go_home(s, now, hour)
            return

        pos = self._pos(s)
        if s.state in ("transit", "on_station", "investigating") and self._battery_check(s, t, pos, now, hour):
            return

        if s.state == "transit":
            self._follow_route(s, pos, now)
            if not s.route:
                if s.purpose == "station":
                    self._set(s, "on_station", now, s.station or "")
                    s.patrol_idx, s.patrol_dir = 0, 1
                    if s.relieving:
                        self._hand_over(s, now, hour)
                elif s.purpose == "investigate":
                    self._set(s, "investigating", now, "over alert location")
                    s.investigate_until = now + self.investigate_hold_s
                    if s.investigate is not None:
                        s.vehicle.look_at(*self.frame.to_latlon(*s.investigate))
        elif s.state == "on_station":
            self._patrol(s, pos, now)
        elif s.state == "investigating":
            if s.investigate_until is not None and now >= s.investigate_until:
                s.investigate = s.observe = None
                st = self._station(s.resume_station)
                if st is not None and self._holder(st.name) is None:
                    route = self.airspace.plan_route(pos, st.entry, self.spec.patrol_alt_m, hour)
                    if route is not None:
                        s.station = st.name
                        self._fly(s, route, "station", now)
                        return
                self._go_home(s, now, hour)
        elif s.state == "returning":
            if s.route:
                self._follow_route(s, pos, now)
                if not s.route:
                    s.vehicle.land()

    def _battery_check(self, s: Slot, t, pos: XY, now: float, hour: float | None) -> bool:
        st = self._station(s.station)
        th = self._thresholds(s, pos, st.entry if st else pos)
        b = energy.battery_pct(t.battery_pct, t.voltage_v, self.spec)
        batt = b if b is not None else 0.0      # unknown charge: treat as empty and bring it home
        if batt <= th.must_leave_pct:
            if st is not None and s.relief is None:
                self._emit("station_uncovered", "high", s.id, f"{st.name} left without relief (battery {batt:.0f}%)")
            self._go_home(s, now, hour)
            return True
        call = max(th.call_relief_pct, s.early_handoff_pct or 0.0)
        if s.state == "on_station" and s.relief is None and batt <= call:
            s.relief_wanted = True
        return False

    def _hand_over(self, s: Slot, now: float, hour: float | None) -> None:
        old = self.slots.get(s.relieving or "")
        s.relieving = None
        if old is not None and old.state == "on_station" and old.station == s.station:
            old.relief = None
            self._emit("handover", "info", s.id, f"relieved {old.id} on {s.station}")
            self._go_home(old, now, hour)

    # ── Fleet-level assignment ────────────────────────────────────────────────

    def _assign(self, now: float, hour: float | None) -> None:
        k = len(self.stations)
        for j, st in enumerate(self.stations):
            holder = self._holder(st.name)
            if holder is None:
                drone = self._pick(exclude=set())
                if drone is None:
                    continue
                drone.station = st.name
                # Cold start: stagger the first handoffs across stations so reliefs
                # interleave instead of the whole fleet cycling in lock-step.
                if self._cold_start and k > 1:
                    band = self.spec.launch_min_pct - self.spec.handoff_pct
                    drone.early_handoff_pct = self.spec.handoff_pct + band * j / k
                self._launch(drone, now, purpose="station")
                continue
            h = self.slots[holder]
            if h.state == "on_station" and h.relief is None and h.relief_wanted:
                drone = self._pick(exclude={h.id})
                if drone is None:
                    continue
                drone.station, drone.relieving = st.name, h.id
                h.relief = drone.id
                h.note = f"relief {drone.id} launched"
                self._launch(drone, now, purpose="station")

    def _pick(self, exclude: set[str]) -> Slot | None:
        cands = [DroneReadiness(s.id, self._battery(s), self._ready(s), s.flight_s)
                 for s in self.slots.values() if s.id not in exclude and s.state == "ground"]
        pid = pick_relief(cands)
        return self.slots[pid] if pid else None

    def _ready(self, s: Slot) -> bool:
        t = s.vehicle.telemetry()
        return (s.state == "ground" and t.connected and not t.armed
                and not energy.launch_blockers(self.spec, self._battery(s), t.battery_temp_c))

    def _battery(self, s: Slot) -> float:
        t = s.vehicle.telemetry()
        b = energy.battery_pct(t.battery_pct, t.voltage_v, self.spec)
        return b if b is not None else 0.0

    def _holder(self, station: str) -> str | None:
        """Drone currently responsible for a station (excluding reliefs still en route)."""
        for s in self.slots.values():
            if s.station == station and s.relieving is None and s.state in ("launching", "transit", "on_station"):
                return s.id
        return None

    # ── Commands ──────────────────────────────────────────────────────────────

    def _launch(self, s: Slot, now: float, purpose: str) -> None:
        v = s.vehicle
        s.purpose = purpose
        if not (v.set_mode("GUIDED") and v.arm() and v.takeoff(self.spec.patrol_alt_m)):
            self._release(s)
            s.station = None
            self._set(s, "fault", now, "launch refused (check pre-arm)")
            self._emit("launch_failed", "medium", s.id, "autopilot refused the launch")
            return
        self._set(s, "launching", now, purpose)

    def _launch_target(self, s: Slot) -> XY | None:
        if s.purpose == "investigate":
            return s.observe or s.investigate
        st = self._station(s.station)
        return st.entry if st else None

    def _fly(self, s: Slot, route: list[XY], purpose: str, now: float) -> None:
        s.route, s.purpose = list(route), purpose
        s.last_goto = -1e9
        self._set(s, "transit" if purpose != "home" else "returning", now, purpose)
        self._follow_route(s, self._pos(s), now)

    def _follow_route(self, s: Slot, pos: XY, now: float) -> None:
        while s.route and dist(pos, s.route[0]) <= ARRIVE_M:
            s.route.pop(0)
            s.last_goto = -1e9
        if s.route and now - s.last_goto >= GOTO_RESEND_S:
            self._goto(s, s.route[0], now)

    def _patrol(self, s: Slot, pos: XY, now: float) -> None:
        st = self._station(s.station)
        if st is None:
            return
        target = st.loop[s.patrol_idx]
        if dist(pos, target) <= ARRIVE_M and len(st.loop) > 1:
            nxt = s.patrol_idx + s.patrol_dir
            if not 0 <= nxt < len(st.loop):
                s.patrol_dir *= -1
                nxt = s.patrol_idx + s.patrol_dir
            s.patrol_idx = nxt
            target = st.loop[nxt]
            s.last_goto = -1e9
        if now - s.last_goto >= GOTO_RESEND_S:
            self._goto(s, target, now)

    def _goto(self, s: Slot, target: XY, now: float) -> None:
        if s.vehicle.goto(*self.frame.to_latlon(*target), self.spec.patrol_alt_m):
            s.last_goto, s.goto_failures = now, 0
            return
        s.goto_failures += 1
        s.last_goto = now               # retry after GOTO_RESEND_S, not every tick
        if s.goto_failures == MAX_GOTO_FAILURES:
            # Refused by the guard (airspace) or the autopilot: stop and bring it home.
            self._emit("goto_refused", "medium", s.id, f"commands refused {s.goto_failures}x; returning home")
            s.vehicle.hold()
            if s.purpose != "home":
                self._go_home(s, now, None)
            else:
                s.vehicle.rtl()
                s.route = []

    def _go_home(self, s: Slot, now: float, hour: float | None) -> None:
        self._release(s)
        s.station = None
        s.investigate = s.observe = None
        route = self.airspace.plan_route(self._pos(s), s.home, self.spec.patrol_alt_m, hour)
        if route is None:
            s.vehicle.rtl()             # no legal path: the autopilot's direct RTL is the safe fallback
            s.route, s.purpose = [], "home"
            self._set(s, "returning", now, "RTL (no corridor route)")
            return
        self._fly(s, route, "home", now)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _release(self, s: Slot) -> None:
        """Drop relief links that involve this drone."""
        self._release_relief(s)
        if s.relieving:
            old = self.slots.get(s.relieving)
            if old is not None and old.relief == s.id:
                old.relief = None       # relief_wanted stays set: another relief is picked next tick
            s.relieving = None

    def _release_relief(self, s: Slot) -> None:
        if s.relief:
            r = self.slots.get(s.relief)
            if r is not None and r.relieving == s.id:
                r.relieving = None          # the relief simply takes over the station
            s.relief = None

    def _station(self, name: str | None) -> Station | None:
        return next((st for st in self.stations if st.name == name), None)

    def _pos(self, s: Slot) -> XY:
        t = s.vehicle.telemetry()
        return self.frame.to_xy(t.lat, t.lon) if t.lat is not None else s.home

    def _thresholds(self, s: Slot, pos: XY, station: XY) -> energy.Thresholds:
        t = s.vehicle.telemetry()
        return energy.thresholds(pos, station, s.home, self.spec, overlap_s=self.overlap_s,
                                 wind_speed_ms=t.wind_speed_ms or 0.0, wind_from_deg=t.wind_dir_deg or 0.0,
                                 battery_temp_c=t.battery_temp_c)

    def _set(self, s: Slot, state: str, now: float, note: str = "") -> None:
        if s.state != state:
            log.info("drone %s: %s -> %s %s", s.id, s.state, state, note)
            if state != "on_station":
                s.relief_wanted = False
            if state in ("returning", "ground", "lost", "pilot", "fault"):
                s.early_handoff_pct = None
        s.state, s.since, s.note = state, now, note

    def _emit(self, kind: str, severity: str, drone: str | None, message: str) -> None:
        ev = {"kind": kind, "severity": severity, "drone": drone, "message": message}
        self.events.append(ev)
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:
                log.exception("fleet event handler failed")
