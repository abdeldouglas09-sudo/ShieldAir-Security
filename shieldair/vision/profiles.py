"""Security detection profiles.

A profile turns georeferenced detections from one camera into security events.
Profiles are pure logic (no I/O, no model), keep only the per-track state they
need, and are driven by the caller's clock, so they run identically on live
video, recorded footage and in tests.

    perimeter     person / vehicle inside a secured area (fenced yard, closed
                  amenity, backstage) during armed hours; approach inside a buffer
    vehicle       vehicle dwelling in a restricted zone (fire lane, loading dock,
                  pedestrian plaza) outside its allowed hours
    crowd         people per square metre in a zone, plus sudden growth (surge)
    loitering     a person staying within a small radius for too long

Thresholds marked GUESS need tuning on site footage. Crowd density from
detections undercounts in very dense crowds (occlusion); treat the levels as
early warnings for staff, not as a safety certification.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

from ..geo import XY, LocalFrame, area, centroid, contains, dist, distance_to_polygon
from .detection import PERSON, VEHICLE_LABELS, Detection, SecurityEvent, Severity

TRACK_FORGET_S = 30.0


def _hours_contain(hours: tuple[float, float] | None, hour: float | None) -> bool:
    """True if `hour` lies in [start, end) (wrapping midnight). None hours = always."""
    if hours is None or hour is None:
        return True
    start, end = hours
    return start <= hour < end if start <= end else (hour >= start or hour < end)


@dataclass
class NamedArea:
    name: str
    polygon: list[XY]

    def __post_init__(self) -> None:
        if len(self.polygon) < 3:
            raise ValueError(f"area {self.name!r} needs at least 3 points")


class DetectionProfile(ABC):
    kind: str = "profile"

    def __init__(self, name: str, min_confidence: float = 0.4):
        self.name = name
        self.min_confidence = min_confidence

    def usable(self, d: Detection, labels: frozenset[str] | set[str]) -> bool:
        return d.label in labels and d.confidence >= self.min_confidence and d.ground is not None

    @abstractmethod
    def evaluate(self, detections: list[Detection], now: float, hour: float | None = None) -> list[SecurityEvent]:
        ...


class PerimeterIntrusionProfile(DetectionProfile):
    kind = "perimeter"

    def __init__(self, name: str, secured: list[XY], *, approach_buffer_m: float = 15.0,
                 armed_hours: tuple[float, float] | None = None, include_vehicles: bool = True,
                 min_confidence: float = 0.45):
        super().__init__(name, min_confidence)
        self.area = NamedArea(name, secured)
        self.approach_buffer_m = approach_buffer_m
        self.armed_hours = armed_hours
        self.labels = frozenset({PERSON} | (VEHICLE_LABELS if include_vehicles else set()))

    def evaluate(self, detections, now, hour=None):
        if not _hours_contain(self.armed_hours, hour):
            return []
        inside, near = [], []
        for d in detections:
            if not self.usable(d, self.labels):
                continue
            gap = distance_to_polygon(self.area.polygon, d.ground)
            if gap == 0.0:
                inside.append(d)
            elif gap <= self.approach_buffer_m:
                near.append(d)
        events = []
        for group, kind, sev, verb in ((inside, "perimeter_intrusion", Severity.HIGH, "inside"),
                                       (near, "perimeter_approach", Severity.LOW, "approaching")):
            if not group:
                continue
            labels = sorted({d.label for d in group})
            pts = [d.ground for d in group]
            events.append(SecurityEvent(
                kind=kind, severity=sev, zone=self.name, at=now, count=len(group),
                message=f"{len(group)} {'/'.join(labels)} {verb} {self.name}",
                position=centroid(pts) if len(pts) > 2 else pts[0],
                track_ids=sorted(d.track_id for d in group if d.track_id is not None),
                confidence=max(d.confidence for d in group), sensor=group[0].sensor,
            ))
        return events


class UnauthorizedVehicleProfile(DetectionProfile):
    kind = "vehicle"

    def __init__(self, name: str, zones: list[NamedArea], *, min_dwell_s: float = 20.0,
                 allowed_hours: tuple[float, float] | None = None, min_confidence: float = 0.45):
        super().__init__(name, min_confidence)
        self.zones = zones
        self.min_dwell_s = min_dwell_s
        self.allowed_hours = allowed_hours
        self._first_seen: dict[tuple[str, int, str], float] = {}
        self._last_seen: dict[tuple[str, int, str], float] = {}
        self._reported: set[tuple[str, int, str]] = set()

    def evaluate(self, detections, now, hour=None):
        self._forget(now)
        if self.allowed_hours is not None and _hours_contain(self.allowed_hours, hour):
            return []
        events = []
        for d in detections:
            if not self.usable(d, VEHICLE_LABELS):
                continue
            for z in self.zones:
                if not contains(z.polygon, d.ground):
                    continue
                if d.track_id is None:
                    if self.min_dwell_s > 0:
                        continue      # cannot measure dwell without a track
                    key = None
                else:
                    key = (d.sensor, d.track_id, z.name)
                    self._first_seen.setdefault(key, now)
                    self._last_seen[key] = now
                    if key in self._reported or now - self._first_seen[key] < self.min_dwell_s:
                        continue
                    self._reported.add(key)
                dwell = 0.0 if key is None else now - self._first_seen[key]
                events.append(SecurityEvent(
                    kind="unauthorized_vehicle", severity=Severity.MEDIUM, zone=z.name, at=now,
                    message=f"{d.label} in restricted zone {z.name} for {dwell:.0f} s",
                    position=d.ground, track_ids=[d.track_id] if d.track_id is not None else [],
                    confidence=d.confidence, sensor=d.sensor,
                ))
        return events

    def _forget(self, now: float) -> None:
        for key in [k for k, t in self._last_seen.items() if now - t > TRACK_FORGET_S]:
            self._first_seen.pop(key, None)
            self._last_seen.pop(key, None)
            self._reported.discard(key)


class CrowdMonitoringProfile(DetectionProfile):
    kind = "crowd"

    def __init__(self, name: str, zones: list[NamedArea], *, warn_density: float = 2.0,
                 critical_density: float = 4.0, surge_ratio: float = 1.5, surge_window_s: float = 60.0,
                 surge_min_count: int = 20, min_confidence: float = 0.3):
        super().__init__(name, min_confidence)
        if critical_density < warn_density:
            raise ValueError("critical_density below warn_density")
        self.zones = zones
        self.warn_density = warn_density            # people / m2; GUESS, see module docstring
        self.critical_density = critical_density
        self.surge_ratio = surge_ratio
        self.surge_window_s = surge_window_s
        self.surge_min_count = surge_min_count
        self._history: dict[str, deque[tuple[float, int]]] = {z.name: deque() for z in zones}

    def counts(self, detections: list[Detection]) -> dict[str, int]:
        people = [d.ground for d in detections if self.usable(d, {PERSON})]
        return {z.name: sum(1 for p in people if contains(z.polygon, p)) for z in self.zones}

    def evaluate(self, detections, now, hour=None):
        events = []
        counts = self.counts(detections)
        for z in self.zones:
            n = counts[z.name]
            hist = self._history[z.name]
            while hist and now - hist[0][0] > self.surge_window_s:
                hist.popleft()
            baseline = min((c for _, c in hist), default=None)
            hist.append((now, n))
            a = area(z.polygon)
            density = n / a if a > 0 else 0.0
            pos = centroid(z.polygon)
            if density >= self.warn_density:
                sev = Severity.CRITICAL if density >= self.critical_density else Severity.HIGH
                events.append(SecurityEvent(
                    kind="crowd_density", severity=sev, zone=z.name, at=now, count=n, position=pos,
                    message=f"{n} people in {z.name} ({density:.1f}/m2)",
                ))
            if baseline is not None and n >= self.surge_min_count and n >= self.surge_ratio * max(baseline, 1):
                events.append(SecurityEvent(
                    kind="crowd_surge", severity=Severity.HIGH, zone=z.name, at=now, count=n, position=pos,
                    message=f"crowd in {z.name} grew from {baseline} to {n} within {self.surge_window_s:.0f} s",
                ))
        return events


@dataclass
class _Track:
    points: deque = field(default_factory=deque)   # (t, xy)
    reported: bool = False


class LoiteringProfile(DetectionProfile):
    kind = "loitering"

    def __init__(self, name: str, zones: list[NamedArea] | None = None, *, dwell_s: float = 300.0,
                 radius_m: float = 10.0, active_hours: tuple[float, float] | None = None,
                 min_confidence: float = 0.4):
        super().__init__(name, min_confidence)
        self.zones = zones
        self.dwell_s = dwell_s
        self.radius_m = radius_m
        self.active_hours = active_hours
        self._tracks: dict[tuple[str, int], _Track] = {}

    def _zone_of(self, p: XY) -> str | None:
        if self.zones is None:
            return self.name
        for z in self.zones:
            if contains(z.polygon, p):
                return z.name
        return None

    def evaluate(self, detections, now, hour=None):
        for key in [k for k, tr in self._tracks.items() if now - tr.points[-1][0] > TRACK_FORGET_S]:
            del self._tracks[key]
        if not _hours_contain(self.active_hours, hour):
            return []
        events = []
        for d in detections:
            if d.track_id is None or not self.usable(d, {PERSON}):
                continue
            zone = self._zone_of(d.ground)
            key = (d.sensor, d.track_id)
            if zone is None:
                self._tracks.pop(key, None)
                continue
            tr = self._tracks.setdefault(key, _Track())
            tr.points.append((now, d.ground))
            # Keep only the most recent stretch spent within radius of the latest position.
            while tr.points and dist(tr.points[0][1], d.ground) > 2 * self.radius_m:
                tr.points.popleft()
                tr.reported = False
            span = now - tr.points[0][0]
            pts = [p for _, p in tr.points]
            c = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            if span >= self.dwell_s and all(dist(p, c) <= self.radius_m for p in pts) and not tr.reported:
                tr.reported = True
                events.append(SecurityEvent(
                    kind="loitering", severity=Severity.MEDIUM, zone=zone, at=now, position=c,
                    track_ids=[d.track_id], confidence=d.confidence, sensor=d.sensor,
                    message=f"person loitering in {zone} for {span / 60:.0f} min",
                ))
        return events


# ── Config ────────────────────────────────────────────────────────────────────

def _poly(frame: LocalFrame, pts) -> list[XY]:
    return [frame.to_xy(float(p[0]), float(p[1])) for p in pts]


def _areas(frame: LocalFrame, items) -> list[NamedArea]:
    return [NamedArea(str(z["name"]), _poly(frame, z["polygon"])) for z in items]


def _hours(v) -> tuple[float, float] | None:
    return None if v is None else (float(v[0]), float(v[1]))


def build_profiles(items: list[dict], frame: LocalFrame) -> list[DetectionProfile]:
    """Profiles from the `profiles:` config list (polygons as [lat, lon] pairs)."""
    out: list[DetectionProfile] = []
    for raw in items:
        c = dict(raw)
        kind, name = c.pop("type"), str(c.pop("name"))
        if kind == "perimeter":
            out.append(PerimeterIntrusionProfile(
                name, _poly(frame, c.pop("polygon")), armed_hours=_hours(c.pop("armed_hours", None)), **c))
        elif kind == "vehicle":
            out.append(UnauthorizedVehicleProfile(
                name, _areas(frame, c.pop("zones")), allowed_hours=_hours(c.pop("allowed_hours", None)), **c))
        elif kind == "crowd":
            out.append(CrowdMonitoringProfile(name, _areas(frame, c.pop("zones")), **c))
        elif kind == "loitering":
            zones = c.pop("zones", None)
            out.append(LoiteringProfile(
                name, _areas(frame, zones) if zones else None, active_hours=_hours(c.pop("active_hours", None)), **c))
        else:
            raise ValueError(f"unknown detection profile type {kind!r}")
    return out
