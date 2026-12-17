"""Coverage planning: stations N drones can hold, and their patrol loops.

Each sortie is airborne for U = spec.usable_flight_min (launch-ready charge down
to the return level). Of that, launch, climb, transit out and back and the
descent are overhead, and consecutive drones overlap on station for the
handoff, so one sortie adds  d = U - overhead - overlap  of coverage. A drone
is busy U + charge per sortie, so holding one station takes

    drones_per_station = (U + charge) / d

and N drones (minus spares kept for alert checks and faults) hold
floor((N - spares) / drones_per_station) stations continuously. With fewer
drones than one station needs, the plan falls back to intermittent sorties.
The same timing is used by rotation.build_shift_plan, so the two agree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from ..flight.energy import LAUNCH_OVERHEAD_S, DroneSpec
from ..geo import XY, inset, perimeter_length, point_along
from ..privacy.airspace import Airspace


def sortie_overhead_s(spec: DroneSpec, transit_s: float) -> float:
    """Airborne time per sortie that is not spent on station."""
    return (LAUNCH_OVERHEAD_S + spec.patrol_alt_m / max(spec.climb_ms, 0.1)
            + 2 * transit_s + spec.patrol_alt_m / max(spec.descend_ms, 0.1))


@dataclass
class CoveragePlan:
    drones: int
    spares: int
    drones_per_station: float
    continuous_stations: int
    intermittent: bool              # True: not enough drones for one continuous station

    @property
    def stations(self) -> int:
        return max(self.continuous_stations, 1 if self.intermittent else 0)


def plan_coverage(n_drones: int, spec: DroneSpec, *, spares: int = 0, transit_s: float = 60.0,
                  overlap_s: float = 30.0, max_stations: int | None = None) -> CoveragePlan:
    if n_drones < 0 or spares < 0:
        raise ValueError("drone and spare counts must be >= 0")
    usable_s = spec.usable_flight_min * 60
    per_sortie = usable_s - sortie_overhead_s(spec, transit_s) - overlap_s
    if per_sortie <= 0:
        raise ValueError("endurance too short to reach a station and return")
    per_station = (usable_s + spec.charge_min * 60) / per_sortie
    usable = max(0, n_drones - spares)
    k = int(math.floor(usable / per_station + 1e-9))
    if max_stations is not None:
        k = min(k, max_stations)
    return CoveragePlan(n_drones, spares, round(per_station, 3), k, intermittent=(k == 0 and usable > 0))


@dataclass
class Station:
    name: str
    loop: list[XY]                  # patrol points, flown in order then reversed
    priority: int = 0               # lower = more important; kept when the fleet shrinks
    meta: dict = field(default_factory=dict)

    @property
    def entry(self) -> XY:
        return self.loop[0]


def plan_stations(boundary: list[XY], count: int, airspace: Airspace, *, alt_m: float, inset_m: float = 15.0,
                  spacing_m: float = 40.0, hour: float | None = None) -> list[Station]:
    """Split the (inset) site perimeter into `count` equal arcs, one per station.

    Points the airspace forbids (privacy standoffs, no-fly, quiet zones where
    hovering is not allowed, off-corridor) are dropped; an arc left with no
    legal point is skipped, so the result can be shorter than `count`.
    """
    if count <= 0:
        return []
    ring = inset(boundary, inset_m)
    total = perimeter_length(ring)
    arc = total / count
    stations = []
    for i in range(count):
        n = max(2, int(arc // spacing_m) + 1)
        pts = [point_along(ring, i * arc + arc * j / (n - 1)) for j in range(n)]
        legal = [p for p in pts if not airspace.check_point(p, alt_m, hour) and airspace.station_allowed(p, hour)]
        loop = connect_loop(legal, airspace, alt_m, hour)
        if loop:
            stations.append(Station(f"perimeter-{i + 1}", loop, priority=i))
    return stations


def connect_loop(points: list[XY], airspace: Airspace, alt_m: float, hour: float | None = None) -> list[XY]:
    """Make every leg between consecutive patrol points legal, inserting
    corridor waypoints where the straight leg is not. Stops at the first point
    that cannot be reached, so the loop is always flyable end to end."""
    if not points:
        return []
    out = [points[0]]
    for p in points[1:]:
        if not airspace.check_leg(out[-1], p, alt_m, hour):
            out.append(p)
            continue
        route = airspace.plan_route(out[-1], p, alt_m, hour)
        if route is None:
            break
        out.extend(route)
    return out
