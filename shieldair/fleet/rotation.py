"""Shift rotation for N drones.

`build_shift_plan` produces the timetable for a shift (which drone holds which
station when, and any gaps), for the security team's briefing and for
capacity planning. `pick_relief` is the same choice made live by the
orchestrator: the ready drone with the most battery, ties broken by the
least flight time this shift so wear is spread across the fleet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..flight.energy import LAUNCH_OVERHEAD_S, DroneSpec
from .coverage import sortie_overhead_s


@dataclass
class Sortie:
    drone: str
    station: str
    launch_s: float
    on_station_s: float
    leave_s: float
    land_s: float


@dataclass
class ShiftPlan:
    start_s: float
    end_s: float
    sorties: list[Sortie] = field(default_factory=list)
    gaps: list[tuple[str, float, float]] = field(default_factory=list)   # (station, from, to)
    flight_s: dict[str, float] = field(default_factory=dict)

    def coverage(self, station: str) -> float:
        span = self.end_s - self.start_s
        lost = sum(b - a for s, a, b in self.gaps if s == station)
        return max(0.0, 1.0 - lost / span) if span > 0 else 0.0


@dataclass
class DroneReadiness:
    id: str
    battery_pct: float
    ready: bool
    flight_s: float = 0.0


def pick_relief(candidates: list[DroneReadiness]) -> str | None:
    ready = [c for c in candidates if c.ready]
    if not ready:
        return None
    return max(ready, key=lambda c: (round(c.battery_pct), -c.flight_s, c.id)).id


def build_shift_plan(drone_ids: list[str], stations: list[str], spec: DroneSpec, *, start_s: float,
                     end_s: float, transit_s: float = 60.0, overlap_s: float = 30.0) -> ShiftPlan:
    """Greedy timetable: every station is relieved `overlap_s` before its drone
    must leave, by the drone that is ready soonest (least flown on ties)."""
    if len(set(drone_ids)) != len(drone_ids):
        raise ValueError("duplicate drone ids")
    plan = ShiftPlan(start_s, end_s, flight_s={d: 0.0 for d in drone_ids})
    ready_at = {d: start_s for d in drone_ids}
    climb_s = spec.patrol_alt_m / max(spec.climb_ms, 0.1)
    descend_s = spec.patrol_alt_m / max(spec.descend_ms, 0.1)
    to_station = LAUNCH_OVERHEAD_S + climb_s + transit_s
    duty_s = spec.usable_flight_min * 60 - sortie_overhead_s(spec, transit_s)
    if duty_s <= 0:
        raise ValueError("endurance too short for this transit")
    charge_s = spec.charge_min * 60
    # need[station] = time a fresh drone must be on station
    need = {s: start_s + to_station for s in stations}
    covered_until = {s: start_s for s in stations}
    # Stagger the first relief of each station so the waves interleave: if every
    # station is relieved at the same moment, the whole fleet cycles in lock-step
    # and needs more drones than the steady-state rotation.
    first = {s: True for s in stations}
    stagger = {s: i * (duty_s - overlap_s) / len(stations) for i, s in enumerate(stations)}
    while True:
        open_ = [s for s in stations if need[s] < end_s]
        if not open_ or not drone_ids:
            break
        st = min(open_, key=lambda s: (need[s], stations.index(s)))
        launch_wanted = need[st] - to_station
        drone = min(drone_ids, key=lambda d: (max(ready_at[d], launch_wanted), plan.flight_s[d], d))
        launch = max(ready_at[drone], launch_wanted)
        on = launch + to_station
        if on > covered_until[st] + 1e-6:
            plan.gaps.append((st, covered_until[st], min(on, end_s)))
        leave = on + duty_s - (stagger[st] if first[st] else 0.0)
        first[st] = False
        land = leave + transit_s + descend_s
        plan.sorties.append(Sortie(drone, st, launch, on, leave, land))
        plan.flight_s[drone] += land - launch
        ready_at[drone] = land + charge_s
        covered_until[st] = leave
        need[st] = leave - overlap_s
    for st in stations:
        if covered_until[st] < end_s:
            plan.gaps.append((st, covered_until[st], end_s))
    return plan
