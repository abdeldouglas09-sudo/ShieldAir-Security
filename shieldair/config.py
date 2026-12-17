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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .flight.energy import DroneSpec
from .geo import XY, LocalFrame
from .privacy.airspace import Airspace, Zone, ZoneKind
from .privacy.masking import FacadeMask, PrivacyMasker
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
    names = {f.name for f in dataclasses.fields(DroneSpec)}
    unknown = set(raw) - names
    if unknown:
        raise ConfigError(f"fleet.spec: unknown keys {sorted(unknown)}")
    return DroneSpec(**raw)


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
    masker = PrivacyMasker(facades, margin_px=float(priv.get("margin_px", 12.0))) if facades else None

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

    return SiteConfig(
        name=name, site_type=stype, frame=frame, boundary=boundary, airspace=airspace, spec=spec, drones=drones,
        profiles=build_profiles(profiles_raw, frame), profiles_raw=list(profiles_raw), masker=masker,
        max_speed_ms=float(fleet.get("max_speed_ms", defaults["max_speed_ms"])),
        spares=int(fleet.get("spares", 0)), max_stations=fleet.get("max_stations"),
        station_inset_m=float(fleet.get("station_inset_m", 15.0)), stations=stations,
        notifications=raw.get("notifications", {}) or {}, timezone=str(site.get("timezone", "UTC")),
    )
