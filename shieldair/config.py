"""Site configuration (YAML) -> the objects every package needs.

Polygons and points are [lat, lon] pairs. Secrets (MAVLink signing keys,
webhook secrets, stream secrets) are never stored in the file: the config
names an environment variable and the value is read from the environment.

Site types set safer defaults for where people live or gather:

    apartment  corridors required, min altitude 35 m, max speed 8 m/s (noise),
               facade masking expected
    event      corridors required, crowd zones become no-fly (observe beside a
               crowd, never over it), max speed 8 m/s
    warehouse  corridors optional, min altitude 25 m, max speed 12 m/s

Explicit values in the file always win over these defaults.
"""

from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from .flight.energy import DroneSpec
from .geo import XY, LocalFrame
from .privacy.airspace import Airspace, Zone, ZoneKind
from .privacy.masking import CameraPose, FacadeMask, PrivacyMasker
from .vision.conditions import CONDITIONS, DEFAULT_SETTINGS, ConditionSettings, LightingClassifier, per_condition
from .vision.profiles import DetectionProfile, build_profiles

SITE_TYPES = ("apartment", "warehouse", "event")

SITE_DEFAULTS: dict[str, dict[str, Any]] = {
    "apartment": {"corridor_required": True, "min_alt_m": 35.0, "max_speed_ms": 8.0},
    "event": {"corridor_required": True, "min_alt_m": 30.0, "max_speed_ms": 8.0, "crowd_standoff_m": 15.0},
    "warehouse": {"corridor_required": False, "min_alt_m": 25.0, "max_speed_ms": 12.0},
}


class ConfigError(ValueError):
    pass


@dataclass
class DroneEntry:
    id: str
    type: str = "sim"                      # sim | mavlink
    connection: str = ""
    baud: int = 57600
    target_sysid: int | None = None
    signing_key_env: str | None = None     # env var holding the MAVLink 2 signing passphrase / key
    require_signing: bool = False
    pad: XY | None = None                  # local-frame home pad (default: site home)

    def signing_key(self) -> str:
        if not self.signing_key_env:
            return ""
        value = os.environ.get(self.signing_key_env, "")
        if self.require_signing and not value:
            raise ConfigError(f"drone {self.id}: env var {self.signing_key_env} not set but signing required")
        return value


@dataclass
class SiteConfig:
    name: str
    site_type: str
    frame: LocalFrame
    boundary: list[XY]
    airspace: Airspace
    spec: DroneSpec
    drones: list[DroneEntry]
    profiles: list[DetectionProfile]
    profiles_raw: list[dict]
    masker: PrivacyMasker | None
    max_speed_ms: float
    spares: int = 0
    max_stations: int | None = None
    station_inset_m: float = 15.0
    stations: list[dict] = field(default_factory=list)   # explicit station routes (local frame)
    notifications: dict = field(default_factory=dict)
    timezone: str = "UTC"
    cameras: list["CameraConfig"] = field(default_factory=list)
    conditions: dict[str, ConditionSettings] = field(default_factory=lambda: dict(DEFAULT_SETTINGS))
    lighting: dict = field(default_factory=dict)          # LightingClassifier keyword arguments
    evidence: dict = field(default_factory=dict)          # raw `evidence:` section (dir, pre_s, post_s, clip)
    # A camera alert still waiting for human review (possible weapon) may send a drone to observe it from
    # legal airspace before anyone confirms it. False: the drone goes only once a person confirms.
    investigate_on_pending_review: bool = True

    def weapon_cameras(self) -> set[str]:
        """Names of the cameras a weapon profile runs on."""
        return {str(c) for p in self.profiles_raw if p.get("type") == "weapon" for c in p.get("cameras") or []}

    def lighting_for(self, camera: "CameraConfig | None") -> LightingClassifier:
        fixed = camera.lighting if camera is not None and camera.lighting != "auto" else None
        return LightingClassifier(fixed=fixed, **self.lighting)

    def camera(self, name: str) -> "CameraConfig":
        for c in self.cameras:
            if c.name == name:
                return c
        raise ConfigError(f"no camera named {name!r} (have: {', '.join(c.name for c in self.cameras) or 'none'})")


# Substream / preview-stream URL patterns: Tapo stream2, Hikvision channel x02 (101 = main),
# Dahua subtype=1, and generic "sub" / "substream" path segments.
_SUBSTREAM = re.compile(r"stream2|substream|sub_stream|(^|[/_=-])sub($|[/_.&?-])|subtype=[1-9]|channels/\d*0[2-9]$",
                        re.IGNORECASE)


def main_stream_problem(source: str) -> str | None:
    """Why `source` is not a camera's full-resolution main stream, or None if it looks like one.

    Weapon detection needs the main stream (Tapo stream1): small objects in a person's hand
    are lost at substream resolution. Files and webcams are not live main streams either."""
    src = source.strip()
    if src.isdigit():
        return "a webcam index, not a camera's main stream"
    parts = urlsplit(src)
    if parts.scheme.lower() not in ("rtsp", "rtsps"):
        return "not an RTSP camera stream (a file or other source)"
    target = parts.path + ("?" + parts.query if parts.query else "")
    if _SUBSTREAM.search(target):
        return f"{parts.path or '/'} is a substream; use the main stream (Tapo: /stream1)"
    return None


def _req(d: dict, key: str, where: str):
    if key not in d:
        raise ConfigError(f"{where}: missing '{key}'")
    return d[key]


def _latlon(p, where: str) -> tuple[float, float]:
    try:
        lat, lon = float(p[0]), float(p[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ConfigError(f"{where}: expected [lat, lon], got {p!r}") from exc
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ConfigError(f"{where}: coordinate out of range {p!r}")
    return lat, lon


def _poly(frame: LocalFrame, pts, where: str) -> list[XY]:
    if not isinstance(pts, list) or len(pts) < 3:
        raise ConfigError(f"{where}: polygon needs at least 3 [lat, lon] points")
    return [frame.to_xy(*_latlon(p, where)) for p in pts]


def _spec(raw: dict) -> DroneSpec:
    try:
        return DroneSpec(**raw)
    except ValueError as exc:
        raise ConfigError(f"fleet.spec: {exc}") from exc


# Every key the loader understands, per section. Unknown keys are rejected so a
# typo ("standof_m") fails loudly instead of silently using a default. Keep in
# sync with config/site_profile.yaml (a test checks they match).
SCHEMA: dict[str, set[str]] = {
    "": {"site", "airspace", "privacy", "fleet", "profiles", "cameras", "notifications", "vision", "evidence"},
    "site": {"name", "type", "timezone", "home", "boundary"},
    "airspace": {"min_alt_m", "max_alt_m", "geofence_margin_m", "corridor_required", "crowd_standoff_m", "zones",
                 "transit_nodes"},
    "airspace.zones[]": {"name", "kind", "polygon", "standoff_m", "min_alt_m", "quiet_hours"},
    "privacy": {"facades", "margin_px", "drop_overlap", "allow_no_facades"},
    "privacy.facades[]": {"name", "a", "b", "bottom_m", "top_m"},
    "fleet": {"spec", "drones", "spares", "max_stations", "station_inset_m", "stations", "max_speed_ms",
              "investigate_on_pending_review"},
    "fleet.spec": {f.name for f in dataclasses.fields(DroneSpec)},
    "fleet.drones[]": {"id", "type", "connection", "baud", "target_sysid", "signing_key_env", "require_signing", "pad"},
    "fleet.stations[]": {"name", "route", "priority"},
    "cameras[]": {"name", "source", "sensor", "position", "height_m", "heading_deg", "pitch_down_deg", "hfov_deg",
                  "vfov_deg", "mask_outside_site", "outside_margin_m", "mask_sky", "image_masks", "lighting"},
    "notifications": {"cooldown_s", "escalate_after_s", "channels", "routes", "escalation_channels",
                      "dispatch_channels", "review"},
    "notifications.review": {"listen", "secret_env", "audit_log"},
    "notifications.channels[]": {"name", "type", "url", "secret_env"},
    "notifications.routes[]": {"channels", "min_severity", "kinds"},
    "vision": {"conditions", "ir_chroma_max", "dark_luma_max", "hold_frames"},
    "vision.conditions": set(CONDITIONS),
    "vision.conditions.*": {"detector_conf", "min_box_px"},
    "evidence": {"dir", "pre_s", "post_s", "clip"},
}
PROFILE_KEYS: dict[str, set[str]] = {
    "perimeter": {"type", "name", "polygon", "approach_buffer_m", "armed_hours", "include_vehicles", "min_confidence",
                  "confirm_frames", "confirm_s", "confirm_gap_s", "repeat_s"},
    "vehicle": {"type", "name", "zones", "min_dwell_s", "allowed_hours", "min_confidence"},
    "crowd": {"type", "name", "zones", "warn_density", "critical_density", "surge_ratio", "surge_window_s",
              "surge_min_count", "min_confidence"},
    "loitering": {"type", "name", "zones", "dwell_s", "radius_m", "active_hours", "min_confidence"},
    "weapon": {"type", "name", "cameras", "labels", "min_confidence", "confirm_frames", "confirm_s", "confirm_gap_s",
               "repeat_s", "require_person", "active_hours"},
}


def validate_keys(raw: dict) -> None:
    """Raise ConfigError on any key the loader does not know."""
    def check(d, section: str, where: str) -> None:
        if not isinstance(d, dict):
            raise ConfigError(f"{where or 'config'}: expected a mapping")
        unknown = set(d) - SCHEMA[section]
        if unknown:
            raise ConfigError(f"{where or 'config'}: unknown keys {sorted(unknown)}")

    def items(d, key: str, where: str) -> list:
        v = d.get(key) or []
        if not isinstance(v, list):
            raise ConfigError(f"{where}.{key}: expected a list")
        return v

    check(raw, "", "")
    for sec in ("site", "airspace", "privacy", "fleet", "notifications", "vision", "evidence"):
        if raw.get(sec) is not None:
            check(raw[sec], sec, sec)
    conds = (raw.get("vision") or {}).get("conditions")
    if conds is not None:
        check(conds, "vision.conditions", "vision.conditions")
        for k, v in conds.items():
            check(v, "vision.conditions.*", f"vision.conditions.{k}")
    for i, z in enumerate(items(raw.get("airspace") or {}, "zones", "airspace")):
        check(z, "airspace.zones[]", f"airspace.zones[{i}]")
    for i, f in enumerate(items(raw.get("privacy") or {}, "facades", "privacy")):
        check(f, "privacy.facades[]", f"privacy.facades[{i}]")
    fleet = raw.get("fleet") or {}
    if fleet.get("spec") is not None:
        check(fleet["spec"], "fleet.spec", "fleet.spec")
    for key in ("drones", "stations"):
        for i, d in enumerate(items(fleet, key, "fleet")):
            check(d, f"fleet.{key}[]", f"fleet.{key}[{i}]")
    for i, c in enumerate(items(raw, "cameras", "config")):
        check(c, "cameras[]", f"cameras[{i}]")
    n = raw.get("notifications") or {}
    if n.get("review") is not None:
        check(n["review"], "notifications.review", "notifications.review")
    for key in ("channels", "routes"):
        for i, c in enumerate(items(n, key, "notifications")):
            check(c, f"notifications.{key}[]", f"notifications.{key}[{i}]")
    for i, p in enumerate(items(raw, "profiles", "config")):
        kind = p.get("type") if isinstance(p, dict) else None
        if kind not in PROFILE_KEYS:
            raise ConfigError(f"profiles[{i}]: type must be one of {sorted(PROFILE_KEYS)}")
        unknown = set(p) - PROFILE_KEYS[kind]
        if unknown:
            raise ConfigError(f"profiles[{i}] ({kind}): unknown keys {sorted(unknown)}")


@dataclass
class CameraConfig:
    """A fixed camera (e.g. a Tapo on a light pole) or a named video source."""

    name: str
    source: str                     # file path, rtsp:// URL (may contain ${ENV_VAR}), or webcam index
    sensor: str
    pose: CameraPose | None
    masker: PrivacyMasker | None
    lighting: str = "auto"          # auto | day | night (rgb cameras); thermal cameras are always thermal


def _cameras(raw: list, frame: LocalFrame, boundary: list[XY], site_masker: PrivacyMasker | None) -> list[CameraConfig]:
    out = []
    for i, c in enumerate(raw):
        where = f"cameras[{i}]"
        name = str(_req(c, "name", where))
        sensor = str(c.get("sensor", "rgb"))
        if sensor not in ("rgb", "thermal"):
            raise ConfigError(f"{where}: sensor must be rgb or thermal")
        lighting = str(c.get("lighting", "auto"))
        if lighting not in ("auto", "day", "night"):
            raise ConfigError(f"{where}: lighting must be auto, day or night")
        pose = None
        if c.get("position") is not None:
            x, y = frame.to_xy(*_latlon(c["position"], where))
            pose = CameraPose(x, y, float(_req(c, "height_m", where)), float(_req(c, "heading_deg", where)),
                              float(_req(c, "pitch_down_deg", where)), float(c.get("hfov_deg", 100.0)),
                              float(c.get("vfov_deg", 55.0)))
        image_masks = []
        for j, poly in enumerate(c.get("image_masks", []) or []):
            pts = [(float(u), float(v)) for u, v in poly]
            if len(pts) < 3 or not all(0 <= u <= 1 and 0 <= v <= 1 for u, v in pts):
                raise ConfigError(f"{where}.image_masks[{j}]: needs 3+ [u, v] points in 0..1")
            image_masks.append(pts)
        outside = bool(c.get("mask_outside_site", True))
        if outside and pose is None:
            raise ConfigError(f"{where}: mask_outside_site needs position, height_m, heading_deg and pitch_down_deg "
                              "(or set mask_outside_site: false)")
        base = site_masker or PrivacyMasker([])
        masker = base.with_camera(image_masks=image_masks, watch_area=boundary if outside else None,
                                  watch_margin_m=float(c.get("outside_margin_m", 10.0)),
                                  mask_sky=bool(c.get("mask_sky", True)))
        if not (masker.facades or masker.image_masks or masker.watch_area):
            masker = None
        out.append(CameraConfig(name, str(_req(c, "source", where)), sensor, pose, masker, lighting))
    if len({c.name for c in out}) != len(out):
        raise ConfigError("duplicate camera names")
    return out


def load_site(source: str | Path | dict) -> SiteConfig:
    if isinstance(source, dict):
        raw = source
    else:
        with open(source, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    try:
        return _build(raw)
    except ConfigError:
        raise
    except (TypeError, ValueError, KeyError) as exc:
        raise ConfigError(str(exc)) from exc


def _build(raw: dict) -> SiteConfig:
    validate_keys(raw)
    site = _req(raw, "site", "config")
    name = str(_req(site, "name", "site"))
    stype = str(site.get("type", "warehouse"))
    if stype not in SITE_TYPES:
        raise ConfigError(f"site.type must be one of {SITE_TYPES}")
    defaults = SITE_DEFAULTS[stype]
    home = _latlon(_req(site, "home", "site"), "site.home")
    frame = LocalFrame(*home)
    boundary = _poly(frame, _req(site, "boundary", "site"), "site.boundary")

    air = raw.get("airspace", {}) or {}
    zones = []
    for i, z in enumerate(air.get("zones", []) or []):
        where = f"airspace.zones[{i}]"
        zones.append(Zone(
            name=str(_req(z, "name", where)), kind=ZoneKind(_req(z, "kind", where)),
            polygon=_poly(frame, _req(z, "polygon", where), where), standoff_m=float(z.get("standoff_m", 0.0)),
            min_alt_m=z.get("min_alt_m"), quiet_hours=tuple(z["quiet_hours"]) if z.get("quiet_hours") else None,
        ))

    profiles_raw = raw.get("profiles", []) or []
    if stype == "event":
        # Never overfly people: every crowd zone is a no-fly zone with a standoff.
        standoff = float(air.get("crowd_standoff_m", defaults["crowd_standoff_m"]))
        for p in profiles_raw:
            if p.get("type") == "crowd":
                for z in p.get("zones", []):
                    zones.append(Zone(f"crowd:{z['name']}", ZoneKind.NO_FLY,
                                      _poly(frame, z["polygon"], f"profiles.{p.get('name')}"), standoff_m=standoff))

    airspace = Airspace(
        geofence=boundary, zones=zones,
        min_alt_m=float(air.get("min_alt_m", defaults["min_alt_m"])),
        max_alt_m=float(air.get("max_alt_m", 120.0)),
        geofence_margin_m=float(air.get("geofence_margin_m", 0.0)),
        corridor_required=bool(air.get("corridor_required", defaults["corridor_required"])),
        transit_nodes=[frame.to_xy(*_latlon(p, "airspace.transit_nodes")) for p in air.get("transit_nodes", []) or []],
    )

    priv = raw.get("privacy", {}) or {}
    facades = [FacadeMask(str(f["name"]), frame.to_xy(*_latlon(f["a"], "privacy.facades")),
                          frame.to_xy(*_latlon(f["b"], "privacy.facades")),
                          float(f.get("bottom_m", 0.0)), float(f.get("top_m", 30.0)))
               for f in priv.get("facades", []) or []]
    if stype == "apartment" and not facades and not priv.get("allow_no_facades", False):
        raise ConfigError("apartment sites need privacy.facades (windows / balconies to mask); "
                          "set privacy.allow_no_facades: true to override")
    masker = PrivacyMasker(facades, margin_px=float(priv.get("margin_px", 12.0)),
                           drop_overlap=float(priv.get("drop_overlap", 0.5))) if facades else None

    fleet = raw.get("fleet", {}) or {}
    spec = _spec(fleet.get("spec", {}) or {})
    drones = []
    for i, d in enumerate(_req(fleet, "drones", "fleet")):
        d = dict(d)
        pad = d.pop("pad", None)
        entry = DroneEntry(**{**d, "id": str(_req(d, "id", f"fleet.drones[{i}]"))})
        if entry.type not in ("sim", "mavlink"):
            raise ConfigError(f"drone {entry.id}: type must be sim or mavlink")
        if entry.type == "mavlink" and not entry.connection:
            raise ConfigError(f"drone {entry.id}: mavlink drones need a connection string")
        entry.pad = frame.to_xy(*_latlon(pad, f"drone {entry.id} pad")) if pad else None
        drones.append(entry)
    if not drones:
        raise ConfigError("fleet.drones is empty")
    if len({d.id for d in drones}) != len(drones):
        raise ConfigError("duplicate drone ids")
    sysids = [d.target_sysid for d in drones if d.target_sysid is not None]
    if len(set(sysids)) != len(sysids):
        raise ConfigError("two drones share a MAVLink target_sysid")

    stations = []
    for i, st in enumerate(fleet.get("stations", []) or []):
        where = f"fleet.stations[{i}]"
        route = [frame.to_xy(*_latlon(p, where)) for p in _req(st, "route", where)]
        if not route:
            raise ConfigError(f"{where}: empty route")
        stations.append({"name": str(_req(st, "name", where)), "route": route, "priority": int(st.get("priority", i))})

    cameras = _cameras(raw.get("cameras", []) or [], frame, boundary, masker)
    by_name = {c.name: c for c in cameras}
    for i, p in enumerate(profiles_raw):
        try:
            per_condition(p.get("min_confidence"), 0.4)
        except ValueError as exc:
            raise ConfigError(f"profiles[{i}].min_confidence: {exc}") from exc
        if p.get("type") != "weapon":
            continue
        where = f"profiles[{i}] (weapon)"
        cams = p.get("cameras") or []
        if not cams or not p.get("labels"):
            raise ConfigError(f"{where}: needs cameras (fixed cameras it runs on) and labels (model weapon classes)")
        for cname in cams:
            if cname not in by_name:
                raise ConfigError(f"{where}: no camera named {cname!r} in cameras:")
            if by_name[cname].sensor == "thermal":
                raise ConfigError(f"{where}: {cname} is thermal; weapons are not reliably visible in thermal")
            src = by_name[cname].source
            if src.strip().startswith("${") and src.strip().endswith("}") and src.count("${") == 1:
                continue        # whole URL from the environment: `shieldair detect` checks it once expanded
            problem = main_stream_problem(src)
            if problem:
                raise ConfigError(f"{where}: camera {cname} source {problem}. Weapon detection runs only on a "
                                  "close camera's main stream (replay a clip with detect --allow-clip-replay)")

    vis = raw.get("vision", {}) or {}
    conditions = dict(DEFAULT_SETTINGS)
    for k, v in (vis.get("conditions") or {}).items():
        base = DEFAULT_SETTINGS[k]
        conditions[k] = ConditionSettings(float(v.get("detector_conf", base.detector_conf)),
                                          float(v.get("min_box_px", base.min_box_px)))
    lighting = {k: float(vis[k]) for k in ("ir_chroma_max", "dark_luma_max") if k in vis}
    if "hold_frames" in vis:
        lighting["hold_frames"] = int(vis["hold_frames"])

    notif = raw.get("notifications", {}) or {}
    chan_names = {c.get("name") for c in notif.get("channels", []) or []}
    has_weapon = any(p.get("type") == "weapon" for p in profiles_raw)
    dispatch = notif.get("dispatch_channels", []) or []
    for c in dispatch:
        if (chan_names or has_weapon) and c not in chan_names:
            raise ConfigError(f"notifications.dispatch_channels: unknown channel {c!r}")
    if has_weapon:
        # Without named dispatch channels the review gate has nothing to hold back: every routed channel,
        # a responder pager included, would get an unconfirmed weapon alert.
        if not dispatch:
            raise ConfigError("a weapon profile needs notifications.dispatch_channels: the channels that send "
                              "people, which get a possible weapon only after a person confirms it")
        review = notif.get("review") or {}
        if not review.get("secret_env"):
            raise ConfigError("a weapon profile needs notifications.review.secret_env: the signed endpoint "
                              "operators use to confirm or reject (shieldair review)")
        routed = {c for r in notif.get("routes", []) or [] for c in r.get("channels", [])} or chan_names
        if not (routed - set(dispatch)):
            raise ConfigError("a weapon profile needs a review channel: route at least one channel that is not "
                              "in dispatch_channels, where operators see pending alerts")

    return SiteConfig(
        name=name, site_type=stype, frame=frame, boundary=boundary, airspace=airspace, spec=spec, drones=drones,
        profiles=build_profiles(profiles_raw, frame), profiles_raw=list(profiles_raw), masker=masker,
        max_speed_ms=float(fleet.get("max_speed_ms", defaults["max_speed_ms"])),
        spares=int(fleet.get("spares", 0)), max_stations=fleet.get("max_stations"),
        station_inset_m=float(fleet.get("station_inset_m", 15.0)), stations=stations,
        notifications=raw.get("notifications", {}) or {}, timezone=str(site.get("timezone", "UTC")),
        cameras=cameras, conditions=conditions, lighting=lighting, evidence=raw.get("evidence", {}) or {},
        investigate_on_pending_review=bool(fleet.get("investigate_on_pending_review", True)),
    )
