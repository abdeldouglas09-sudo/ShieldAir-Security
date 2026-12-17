"""Wires the packages together for one site.

    frames ─▶ VisionPipeline (per drone) ─▶ SecurityEvents ─▶ AlertRouter ─▶ channels
    fleet events (link loss, uncovered station, pilot takeover) ─▶ AlertRouter
    external reports (fixed camera, guard radio) ─▶ FleetOrchestrator.investigate

This is the only module that knows about all of them; the packages
themselves stay independent.
"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from .config import ConfigError, SiteConfig
from .fleet.coverage import Station, plan_coverage, plan_stations
from .fleet.orchestrator import FleetOrchestrator
from .flight.guard import GuardedVehicle
from .flight.sim import SimVehicle
from .flight.vehicle import Vehicle
from .geo import XY
from .notifications.channels import Channel, LogChannel, WebhookChannel
from .notifications.router import AlertRouter, Route
from .privacy.masking import CameraPose
from .vision.detection import Severity
from .vision.pipeline import Detector, FrameResult, VisionPipeline
from .vision.profiles import build_profiles

log = logging.getLogger(__name__)

FLEET_SEVERITY = {"info": Severity.INFO, "low": Severity.LOW, "medium": Severity.MEDIUM, "high": Severity.HIGH,
                  "critical": Severity.CRITICAL}


def build_vehicles(cfg: SiteConfig, *, local_hour=None) -> dict[str, GuardedVehicle]:
    out = {}
    for d in cfg.drones:
        if d.type == "sim":
            lat, lon = cfg.frame.to_latlon(*(d.pad or (0.0, 0.0)))
            inner: Vehicle = SimVehicle(lat, lon, sysid=d.target_sysid, cruise_ms=cfg.spec.cruise_speed_ms,
                                        drain_pct_per_min=100.0 / cfg.spec.endurance_min,
                                        charge_pct_per_min=(cfg.spec.launch_min_pct - cfg.spec.reserve_pct)
                                        / max(cfg.spec.charge_min, 1.0))
        else:
            from .flight.mavlink import MavlinkVehicle     # needs pymavlink

            inner = MavlinkVehicle(d.connection, d.baud, target_sysid=d.target_sysid,
                                   signing_secret=d.signing_key(), require_signing=d.require_signing)
        kw = {"local_hour": local_hour} if local_hour is not None else {}
        out[d.id] = GuardedVehicle(inner, cfg.airspace, cfg.frame, max_speed_ms=cfg.max_speed_ms, **kw)
    return out


def build_stations(cfg: SiteConfig, hour: float | None = None) -> list[Station]:
    if cfg.stations:
        stations = [Station(s["name"], s["route"], s["priority"]) for s in cfg.stations]
        for st in stations:
            for p in st.loop:
                bad = cfg.airspace.check_point(p, cfg.spec.patrol_alt_m, hour)
                if bad:
                    raise ConfigError(f"station {st.name}: point {p} breaks airspace rules: {bad[0].detail}")
    else:
        stations = None
    plan = plan_coverage(len(cfg.drones), cfg.spec, spares=cfg.spares, max_stations=cfg.max_stations)
    if stations is not None:
        return sorted(stations, key=lambda s: s.priority)[:plan.stations]
    return plan_stations(cfg.boundary, plan.stations, cfg.airspace, alt_m=cfg.spec.patrol_alt_m,
                         inset_m=cfg.station_inset_m, hour=hour)


def build_router(cfg: SiteConfig, channels: list[Channel] | None = None) -> AlertRouter:
    n = cfg.notifications
    if channels is None:
        channels = []
        for c in n.get("channels", [{"name": "log", "type": "log"}]):
            if c["type"] == "log":
                channels.append(LogChannel(c["name"]))
            elif c["type"] == "webhook":
                secret = os.environ.get(c["secret_env"], "")
                if not secret:
                    raise ConfigError(f"channel {c['name']}: env var {c['secret_env']} not set")
                channels.append(WebhookChannel(c["name"], c["url"], secret.encode()))
            else:
                raise ConfigError(f"unknown channel type {c['type']!r}")
    names = {c.name for c in channels}
    routes = []
    for r in n.get("routes", []):
        chans = [c for c in r["channels"] if c in names]   # injected channels may replace configured ones
        if chans:
            routes.append(Route(chans, Severity[r.get("min_severity", "low").upper()],
                                set(r["kinds"]) if r.get("kinds") else None))
    routes = routes or [Route(sorted(names), Severity.INFO)]
    escalation = [c for c in n.get("escalation_channels", []) or [] if c in names] or None
    return AlertRouter(cfg.name, channels, routes, frame=cfg.frame,
                       cooldown_s=float(n.get("cooldown_s", 120.0)),
                       escalate_after_s=float(n.get("escalate_after_s", 90.0)),
                       escalation_channels=escalation)


class SecurityOperations:
    def __init__(self, cfg: SiteConfig, *, vehicles: dict[str, Vehicle] | None = None,
                 detector: Detector | None = None, channels: list[Channel] | None = None):
        self.cfg = cfg
        self.tz = ZoneInfo(cfg.timezone)
        self.router = build_router(cfg, channels)
        self.vehicles = vehicles if vehicles is not None else build_vehicles(cfg, local_hour=self.local_hour)
        self.stations = build_stations(cfg, self.local_hour())
        homes = {d.id: d.pad or (0.0, 0.0) for d in cfg.drones}
        self.fleet = FleetOrchestrator(self.vehicles, self.stations, cfg.airspace, cfg.frame, cfg.spec,
                                       homes=homes, on_event=self._fleet_event)
        self._now = 0.0
        # One pipeline per drone, each with its own profile instances (track / dwell state is per camera).
        self.pipelines: dict[str, VisionPipeline] = {}
        if detector is not None:
            for d in cfg.drones:
                self.pipelines[d.id] = VisionPipeline(detector, build_profiles(cfg.profiles_raw, cfg.frame),
                                                      masker=cfg.masker, drone_id=d.id)

    def local_hour(self) -> float:
        n = datetime.now(self.tz)
        return n.hour + n.minute / 60

    def _fleet_event(self, ev: dict) -> None:
        sev = FLEET_SEVERITY.get(ev["severity"], Severity.MEDIUM)
        if sev >= Severity.MEDIUM:
            self.router.raise_alert(f"fleet_{ev['kind']}", sev, ev.get("drone") or "fleet", ev["message"],
                                    self._now, drone_id=ev.get("drone"), source="fleet")

    def on_frame(self, drone_id: str, frame: np.ndarray, pose: CameraPose | None, now: float, *,
                 sensor: str = "rgb", hour: float | None = None) -> FrameResult:
        self._now = now
        res = self.pipelines[drone_id].process(frame, pose, now, sensor=sensor,
                                               hour=self.local_hour() if hour is None else hour)
        for ev in res.events:
            alert = self.router.ingest(ev, now)
            if ev.severity >= Severity.HIGH and ev.position is not None and alert.occurrences == 1:
                self.vehicles[drone_id].look_at(*self.cfg.frame.to_latlon(*ev.position))
        return res

    def report_external(self, point: XY, kind: str, severity: Severity, message: str, now: float,
                        hour: float | None = None) -> str | None:
        """A fixed camera, access-control panel or guard reported something: alert + send a drone."""
        self._now = now
        lat, lon = self.cfg.frame.to_latlon(*point)
        self.router.raise_alert(kind, severity, "external", message, now, lat=lat, lon=lon, source="operator")
        return self.fleet.investigate(point, now, self.local_hour() if hour is None else hour, reason=message)

    def step(self, now: float | None = None, hour: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self._now = now
        self.fleet.step(now, self.local_hour() if hour is None else hour)
        self.router.tick(now)
