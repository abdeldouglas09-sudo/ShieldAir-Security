"""Airspace rules for a site, in the site's local metre frame.

Zone kinds:

    no_fly     never enter (plus standoff_m): pools, playgrounds, stages, helipads,
               neighbouring properties
    privacy    residential buildings: keep standoff_m away from the facades unless
               at or above min_alt_m (None = never overfly). Cameras are also masked
               against these facades (masking.py)
    quiet      noise-sensitive areas: during quiet_hours the drone must be at or
               above min_alt_m and may not hold a patrol station there
    corridor   approved flight areas. With `corridor_required` (apartment complexes,
               events) every point of every flight must lie inside a corridor

All checks are pure functions of position, altitude and local hour so the
same rules run in the planner, the flight guard and the tests.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from enum import Enum

from ..geo import XY, contains, dist, distance_to_polygon

SAMPLE_STEP_M = 2.0


class ZoneKind(str, Enum):
    NO_FLY = "no_fly"
    PRIVACY = "privacy"
    QUIET = "quiet"
    CORRIDOR = "corridor"


@dataclass
class Zone:
    name: str
    kind: ZoneKind
    polygon: list[XY]
    standoff_m: float = 0.0
    min_alt_m: float | None = None
    quiet_hours: tuple[float, float] | None = None   # local hours [start, end), may wrap midnight

    def __post_init__(self) -> None:
        self.kind = ZoneKind(self.kind)
        if len(self.polygon) < 3:
            raise ValueError(f"zone {self.name!r} needs at least 3 points")

    def near(self, p: XY) -> bool:
        return distance_to_polygon(self.polygon, p) <= self.standoff_m if self.standoff_m else contains(self.polygon, p)

    def quiet_now(self, hour: float | None) -> bool:
        if self.quiet_hours is None:
            return True
        if hour is None:
            return True     # unknown time: be conservative
        start, end = self.quiet_hours
        return start <= hour < end if start <= end else (hour >= start or hour < end)


@dataclass(frozen=True)
class Violation:
    rule: str        # geofence | altitude | no_fly | privacy | quiet | off_corridor
    zone: str
    detail: str


@dataclass
class Airspace:
    geofence: list[XY]
    zones: list[Zone] = field(default_factory=list)
    min_alt_m: float = 20.0
    max_alt_m: float = 120.0                 # FAA Part 107 ceiling (400 ft AGL)
    geofence_margin_m: float = 0.0
    corridor_required: bool = False
    transit_nodes: list[XY] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.geofence) < 3:
            raise ValueError("geofence needs at least 3 points")
        if self.min_alt_m > self.max_alt_m:
            raise ValueError("min_alt_m above max_alt_m")
        if self.corridor_required and not self.corridors:
            raise ValueError("corridor_required but no corridor zones defined")

    @property
    def corridors(self) -> list[Zone]:
        return [z for z in self.zones if z.kind is ZoneKind.CORRIDOR]

    # ── Point / leg checks ────────────────────────────────────────────────────

    def min_alt_at(self, p: XY, hour: float | None = None) -> float:
        floor = self.min_alt_m
        for z in self.zones:
            if z.kind is ZoneKind.QUIET and z.min_alt_m is not None and z.quiet_now(hour) and contains(z.polygon, p):
                floor = max(floor, z.min_alt_m)
        return min(floor, self.max_alt_m)

    def check_point(self, p: XY, alt_m: float | None = None, hour: float | None = None) -> list[Violation]:
        out: list[Violation] = []
        if not contains(self.geofence, p) and distance_to_polygon(self.geofence, p) > self.geofence_margin_m:
            out.append(Violation("geofence", "site", f"({p[0]:.0f}, {p[1]:.0f}) outside the site geofence"))
        if alt_m is not None and alt_m > self.max_alt_m + 1e-6:
            out.append(Violation("altitude", "site", f"{alt_m:.0f} m above ceiling {self.max_alt_m:.0f} m"))
        for z in self.zones:
            if z.kind is ZoneKind.NO_FLY and z.near(p):
                out.append(Violation("no_fly", z.name, "inside no-fly zone"))
            elif z.kind is ZoneKind.PRIVACY and z.near(p):
                if z.min_alt_m is None or alt_m is None or alt_m < z.min_alt_m:
                    out.append(Violation("privacy", z.name, f"within {z.standoff_m:.0f} m of residential facades"))
            elif z.kind is ZoneKind.QUIET and alt_m is not None and z.min_alt_m is not None \
                    and z.quiet_now(hour) and contains(z.polygon, p) and alt_m < z.min_alt_m:
                out.append(Violation("quiet", z.name, f"below {z.min_alt_m:.0f} m during quiet hours"))
        if self.corridor_required and not any(contains(c.polygon, p) for c in self.corridors):
            out.append(Violation("off_corridor", "site", "outside approved flight corridors"))
        return out

    def check_leg(self, a: XY, b: XY, alt_m: float | None = None, hour: float | None = None) -> list[Violation]:
        n = max(1, math.ceil(dist(a, b) / SAMPLE_STEP_M))
        seen: dict[tuple[str, str], Violation] = {}
        for i in range(n + 1):
            t = i / n
            p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            for v in self.check_point(p, alt_m, hour):
                seen.setdefault((v.rule, v.zone), v)
        return list(seen.values())

    def station_allowed(self, p: XY, hour: float | None = None) -> bool:
        """May a drone hold / loiter here (noise: no hovering in quiet zones at quiet hours)?"""
        return not any(z.kind is ZoneKind.QUIET and z.quiet_now(hour) and contains(z.polygon, p) for z in self.zones)

    # ── Route planning ────────────────────────────────────────────────────────

    def plan_route(self, a: XY, b: XY, alt_m: float, hour: float | None = None) -> list[XY] | None:
        """Shortest legal path a -> b through the transit nodes, as the list of
        points to fly to (excluding a). None when no legal path exists."""
        if self.check_point(b, alt_m, hour):
            return None
        # A drone already outside the rules (after a pilot takeover, wind drift)
        # must still be allowed to fly out of them: ignore what is wrong at `a`.
        at_start = {(v.rule, v.zone) for v in self.check_point(a, alt_m, hour)}

        def leg_ok(p: XY, q: XY) -> bool:
            bad = self.check_leg(p, q, alt_m, hour)
            if p == a:
                bad = [v for v in bad if (v.rule, v.zone) not in at_start]
            return not bad

        if leg_ok(a, b):
            return [b]
        nodes = [a, *[n for n in self.transit_nodes if not self.check_point(n, alt_m, hour)], b]
        goal = len(nodes) - 1
        best = {0: 0.0}
        prev: dict[int, int] = {}
        heap = [(0.0, 0)]
        while heap:
            d, i = heapq.heappop(heap)
            if i == goal:
                path = [goal]
                while path[-1] in prev:
                    path.append(prev[path[-1]])
                return [nodes[k] for k in reversed(path[:-1])]
            if d > best.get(i, math.inf):
                continue
            for j in range(len(nodes)):
                if j == i:
                    continue
                nd = d + dist(nodes[i], nodes[j])
                if nd < best.get(j, math.inf) and leg_ok(nodes[i], nodes[j]):
                    best[j] = nd
                    prev[j] = i
                    heapq.heappush(heap, (nd, j))
        return None
