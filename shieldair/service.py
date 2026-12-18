"""Wires the packages together for one site.

    frames ─▶ VisionPipeline (per drone / fixed camera) ─▶ SecurityEvents ─▶ AlertRouter ─▶ channels
                                                     └──▶ EvidenceRecorder (masked snapshot + clip)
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
from .comms.signing import SignatureError
from .notifications.review import DEFAULT_LISTEN, ReviewAudit, ReviewServer
from .notifications.router import AlertRouter, Route
from .privacy.masking import CameraPose
from .vision.detection import Severity
from .vision.evidence import EvidenceRecorder
from .vision.pipeline import Detector, FrameResult, VisionPipeline
from .vision.profiles import build_profiles, weapon_labels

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
                                        charge_pct_per_min=(cfg.spec.launch_min_pct - cfg.spec.return_pct)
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
    dispatch = n.get("dispatch_channels")
    dispatch = [c for c in dispatch if c in names] if dispatch is not None else None
    return AlertRouter(cfg.name, channels, routes, frame=cfg.frame,
                       cooldown_s=float(n.get("cooldown_s", 120.0)),
                       escalate_after_s=float(n.get("escalate_after_s", 90.0)),
                       escalation_channels=escalation, dispatch_channels=dispatch)


def build_review_server(cfg: SiteConfig, router: AlertRouter, listen: str | None = None) -> ReviewServer | None:
    """The signed operator review endpoint (notifications.review), or None if the site has none."""
    rv = cfg.notifications.get("review") or {}
    if not rv.get("secret_env"):
        return None
    secret = os.environ.get(rv["secret_env"], "")
    if not secret:
        raise ConfigError(f"notifications.review: env var {rv['secret_env']} not set")
    try:
        return ReviewServer(router, secret.encode(), listen=listen or str(rv.get("listen", DEFAULT_LISTEN)),
                            audit=ReviewAudit(rv.get("audit_log") or "review_audit.jsonl"))
    except SignatureError as exc:
        raise ConfigError(f"notifications.review: {exc}") from exc


def build_recorder(cfg: SiteConfig, camera: str | None, root: str | None = None) -> EvidenceRecorder | None:
    """Evidence recorder for one camera / drone, if the site (or `root`) names an evidence directory."""
    ev = cfg.evidence
    root = root or ev.get("dir")
    if not root:
        return None
    return EvidenceRecorder(os.path.join(root, camera or "camera"), pre_s=float(ev.get("pre_s", 5.0)),
                            post_s=float(ev.get("post_s", 5.0)), clip=bool(ev.get("clip", True)),
                            camera=camera, site=cfg.name)


def build_camera_pipeline(cfg: SiteConfig, camera, detector: Detector) -> VisionPipeline:
    """Pipeline for a fixed camera: its masks, pose-dependent profiles, its own weapon profiles,
    per-condition thresholds and lighting classifier."""
    name = camera.name if camera is not None else None
    profiles = build_profiles(cfg.profiles_raw, cfg.frame, camera=name)
    return VisionPipeline(detector, profiles, masker=camera.masker if camera is not None else cfg.masker,
                          drone_id=name, conditions=cfg.conditions, lighting=cfg.lighting_for(camera),
                          extra_labels=weapon_labels(profiles))


class CameraRunner:
    """Turns one camera's FrameResults into alerts (router: dedup, routing, signed webhooks,
    review gate) and evidence. Used by `shieldair detect` through run_detection(on_result=...)."""

    def __init__(self, router: AlertRouter, recorder: EvidenceRecorder | None = None, *,
                 on_alert=None, meta: dict | None = None):
        self.router, self.recorder, self.on_alert = router, recorder, on_alert
        self.meta = dict(meta or {})
        self.alerts_created = 0

    def __call__(self, t: float, res: FrameResult, *, tick: bool = True) -> list:
        """Returns (event, alert, new) for each event of the frame."""
        with self.router.lock:             # the review endpoint's thread shares the router
            return self._run(t, res, tick)

    def _run(self, t: float, res: FrameResult, tick: bool) -> list:
        out = []
        if self.recorder is not None:
            self.recorder.add(t, res)
        for ev in res.events:
            alert = self.router.ingest(ev, t)
            out.append((ev, alert, alert.occurrences == 1))
            if alert.occurrences == 1:
                self.alerts_created += 1
                if self.recorder is not None:
                    meta = {**self.meta, "kind": ev.kind, "severity": ev.severity.name.lower(), "zone": ev.zone,
                            "message": ev.message, "sensor": ev.sensor, "condition": ev.condition,
                            "confidence": round(ev.confidence, 3), "track_ids": ev.track_ids,
                            "boxes": [list(map(lambda v: round(v, 4), b)) for b in ev.boxes],
                            "review_required": ev.review_required, "mask_fraction": round(res.mask_fraction, 3),
                            "frame_size": [res.frame.shape[1], res.frame.shape[0]]}
                    refs = self.recorder.start(alert.id, t, meta)
                    for ref in refs:
                        self.router.attach_evidence(alert.id, ref, privacy_masked=True)
                    if refs:
                        self.router.notify(alert.id, "evidence")      # channels learn where the evidence is
        if tick:
            self.router.tick(t)
        return out

    def close(self) -> None:
        if self.recorder is not None:
            self.recorder.close()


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
        self.camera_pipelines: dict[str, VisionPipeline] = {}
        if detector is not None:
            for d in cfg.drones:
                # Drones never get weapon profiles (build_profiles without a camera name).
                self.pipelines[d.id] = VisionPipeline(detector, build_profiles(cfg.profiles_raw, cfg.frame),
                                                      masker=cfg.masker, drone_id=d.id, conditions=cfg.conditions,
                                                      lighting=cfg.lighting_for(None))
            for c in cfg.cameras:
                self.camera_pipelines[c.name] = build_camera_pipeline(cfg, c, detector)
        self.runners = {k: CameraRunner(self.router, build_recorder(cfg, k))
                        for k in [*self.pipelines, *self.camera_pipelines]}
        self._hold_for_review: set[str] = set()      # pending alerts whose drone check waits for a confirm
        self._chain_on_alert = self.router.on_alert
        self.router.on_alert = self._on_alert

    def local_hour(self) -> float:
        n = datetime.now(self.tz)
        return n.hour + n.minute / 60

    def _on_alert(self, alert, event: str) -> None:
        if self._chain_on_alert is not None:
            self._chain_on_alert(alert, event)
        if event == "confirmed" and alert.id in self._hold_for_review:
            # investigate_on_pending_review is off: the drone goes only now that a person confirmed it.
            self._hold_for_review.discard(alert.id)
            if alert.lat is not None:
                self.fleet.investigate(self.cfg.frame.to_xy(alert.lat, alert.lon), self._now, self.local_hour(),
                                       reason=f"confirmed {alert.kind} at {alert.zone}")
        elif event == "resolved":
            self._hold_for_review.discard(alert.id)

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
        for ev, _alert, new in self.runners[drone_id](now, res, tick=False):
            if ev.severity >= Severity.HIGH and ev.position is not None and new:
                self.vehicles[drone_id].look_at(*self.cfg.frame.to_latlon(*ev.position))
        return res

    def on_camera_frame(self, camera: str, frame: np.ndarray, now: float, *,
                        hour: float | None = None) -> FrameResult:
        """A fixed camera's frame. A new HIGH / CRITICAL alert with a map position sends a drone to
        observe it from the legal airspace (corridor, patrol altitude): it never descends or chases.
        An alert waiting for human review (possible weapon) does so only if
        fleet.investigate_on_pending_review is true; otherwise the drone goes once a person confirms."""
        self._now = now
        cam = self.cfg.camera(camera)
        res = self.camera_pipelines[camera].process(frame, cam.pose, now, sensor=cam.sensor,
                                                    hour=self.local_hour() if hour is None else hour)
        for ev, alert, new in self.runners[camera](now, res, tick=False):
            if new and ev.severity >= Severity.HIGH and ev.position is not None:
                if ev.review_required and not self.cfg.investigate_on_pending_review:
                    self._hold_for_review.add(alert.id)
                    continue
                self.fleet.investigate(ev.position, now, self.local_hour() if hour is None else hour,
                                       reason=f"{ev.kind} at {ev.zone} ({camera})")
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
