"""Geometry shared by every package: GPS helpers and a local metre frame.

Sites (apartment complexes, warehouses, event grounds) are at most a few km
across, so an equirectangular projection around the site centre is accurate to
well under a metre. Ported from agrishield-core (geo.py + fleet/geometry.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

EARTH_RADIUS_M = 6_371_000.0

XY = tuple[float, float]       # (east_m, north_m)
LatLon = tuple[float, float]   # (lat, lon)


# ── Spherical helpers (GPS) ───────────────────────────────────────────────────

def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def destination(lat: float, lon: float, bearing: float, distance_m: float) -> LatLon:
    d = distance_m / EARTH_RADIUS_M
    b = math.radians(bearing)
    p1 = math.radians(lat)
    l1 = math.radians(lon)
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(b))
    l2 = l1 + math.atan2(math.sin(b) * math.sin(d) * math.cos(p1), math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 540.0) % 360.0 - 180.0


# ── Local metre frame ─────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LocalFrame:
    """Converts between lat/lon and metres east/north of an origin."""

    lat0: float
    lon0: float

    @property
    def _kx(self) -> float:
        return math.radians(1.0) * EARTH_RADIUS_M * math.cos(math.radians(self.lat0))

    @property
    def _ky(self) -> float:
        return math.radians(1.0) * EARTH_RADIUS_M

    def to_xy(self, lat: float, lon: float) -> XY:
        return ((lon - self.lon0) * self._kx, (lat - self.lat0) * self._ky)

    def to_latlon(self, x: float, y: float) -> LatLon:
        return (self.lat0 + y / self._ky, self.lon0 + x / self._kx)

    @classmethod
    def around(cls, points: list[LatLon]) -> "LocalFrame":
        if not points:
            raise ValueError("LocalFrame.around needs at least one point")
        return cls(sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


# ── Planar helpers ────────────────────────────────────────────────────────────

def dist(a: XY, b: XY) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def bearing(a: XY, b: XY) -> float:
    """Compass bearing (0 = north, 90 = east) from a to b."""
    return (math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) + 360.0) % 360.0


def lerp(a: XY, b: XY, t: float) -> XY:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def signed_area(poly: list[XY]) -> float:
    s = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        s += x1 * y2 - x2 * y1
    return s / 2.0


def area(poly: list[XY]) -> float:
    return abs(signed_area(poly)) if len(poly) >= 3 else 0.0


def centroid(poly: list[XY]) -> XY:
    a = signed_area(poly)
    if abs(a) < 1e-9:
        n = max(1, len(poly))
        return (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)
    cx = cy = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        c = x1 * y2 - x2 * y1
        cx += (x1 + x2) * c
        cy += (y1 + y2) * c
    return (cx / (6 * a), cy / (6 * a))


def contains(poly: list[XY], p: XY) -> bool:
    """Ray-casting point-in-polygon."""
    x, y = p
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def closest_on_segment(p: XY, a: XY, b: XY) -> XY:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return a
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2))
    return (a[0] + t * dx, a[1] + t * dy)


def distance_to_boundary(poly: list[XY], p: XY) -> float:
    return min(dist(p, closest_on_segment(p, poly[i], poly[(i + 1) % len(poly)])) for i in range(len(poly)))


def distance_to_polygon(poly: list[XY], p: XY) -> float:
    """0 inside the polygon, else distance to its boundary."""
    return 0.0 if contains(poly, p) else distance_to_boundary(poly, p)


def _segments_cross(a: XY, b: XY, c: XY, d: XY) -> bool:
    def orient(p: XY, q: XY, r: XY) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)


def segment_hits_polygon(a: XY, b: XY, poly: list[XY], buffer_m: float = 0.0) -> bool:
    """True if segment a-b enters the polygon (or comes within buffer_m of it)."""
    if contains(poly, a) or contains(poly, b):
        return True
    n = len(poly)
    for i in range(n):
        if _segments_cross(a, b, poly[i], poly[(i + 1) % n]):
            return True
    if buffer_m > 0:
        for i in range(n):
            c, d = poly[i], poly[(i + 1) % n]
            if min(dist(c, closest_on_segment(c, a, b)), dist(d, closest_on_segment(d, a, b)),
                   dist(a, closest_on_segment(a, c, d)), dist(b, closest_on_segment(b, c, d))) < buffer_m:
                return True
    return False


def perimeter_length(poly: list[XY]) -> float:
    return sum(dist(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly)))


def point_along(poly: list[XY], s: float) -> XY:
    """Point at arc length s (metres) along the closed polygon boundary."""
    total = perimeter_length(poly)
    s %= total
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        seg = dist(a, b)
        if s <= seg:
            return lerp(a, b, s / seg if seg else 0.0)
        s -= seg
    return poly[0]


def inset(poly: list[XY], d: float) -> list[XY]:
    """Shrink a polygon towards its centroid by roughly d metres (good enough for
    patrol loops on convex-ish site boundaries; exact offsetting is not needed)."""
    c = centroid(poly)
    out = []
    for p in poly:
        r = dist(p, c)
        k = max(0.0, (r - d) / r) if r else 0.0
        out.append((c[0] + (p[0] - c[0]) * k, c[1] + (p[1] - c[1]) * k))
    return out
