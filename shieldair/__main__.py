"""Command line: validate a site config, print its plan, or run it in simulation.

    python -m shieldair check configs/apartment.example.yaml
    python -m shieldair plan  configs/apartment.example.yaml --hours 8
    python -m shieldair sim   configs/apartment.example.yaml --minutes 120 --hour 14
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import ConfigError, load_site
from .fleet.coverage import plan_coverage
from .fleet.rotation import build_shift_plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="shieldair")
    ap.add_argument("command", choices=["check", "plan", "sim"])
    ap.add_argument("config")
    ap.add_argument("--hours", type=float, default=8.0, help="shift length for `plan`")
    ap.add_argument("--minutes", type=float, default=90.0, help="simulated minutes for `sim`")
    ap.add_argument("--hour", type=float, default=14.0, help="local hour of day for `sim`")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    try:
        cfg = load_site(a.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    cov = plan_coverage(len(cfg.drones), cfg.spec, spares=cfg.spares, max_stations=cfg.max_stations)
    print(f"site {cfg.name} ({cfg.site_type}): {len(cfg.drones)} drones, {cov.drones_per_station} drones per "
          f"continuous station -> {cov.continuous_stations} continuous station(s)"
          f"{' (intermittent coverage only)' if cov.intermittent else ''}")
    if a.command == "check":
        return 0

    from .service import build_stations    # imports the flight stack

    stations = build_stations(cfg, a.hour)
    print("stations:", ", ".join(f"{s.name} ({len(s.loop)} pts)" for s in stations) or "none")
    if a.command == "plan":
        plan = build_shift_plan([d.id for d in cfg.drones], [s.name for s in stations], cfg.spec,
                                start_s=0, end_s=a.hours * 3600)
        for s in plan.sorties:
            print(f"  {s.drone:>8} -> {s.station:<14} launch {s.launch_s / 60:6.1f} min, "
                  f"on station {s.on_station_s / 60:6.1f}-{s.leave_s / 60:6.1f} min")
        for st in stations:
            print(f"  coverage {st.name}: {plan.coverage(st.name) * 100:.1f}%")
        return 0

    from .notifications.channels import MemoryChannel
    from .service import SecurityOperations

    sink = MemoryChannel("memory")
    if any(d.type != "sim" for d in cfg.drones):
        print("sim needs a config whose drones are all type: sim", file=sys.stderr)
        return 2
    from .service import build_vehicles

    ops = SecurityOperations(cfg, channels=[sink], vehicles=build_vehicles(cfg, local_hour=lambda: a.hour))
    dt = 1.0
    t = 0.0
    while t < a.minutes * 60:
        for v in ops.vehicles.values():
            v.step(dt)
        ops.step(t, a.hour)
        t += dt
        if int(t) % 600 == 0:
            st = ops.fleet.status()
            print(f"t={t / 60:5.0f} min  uncovered={st['uncovered']}  " +
                  " ".join(f"{d['id']}:{d['state']}" for d in st["drones"]))
    print(f"alerts: {len(ops.router.alerts)}")
    for al in ops.router.alerts.values():
        print(f"  [{al.severity.name}] {al.kind} {al.zone}: {al.message} (x{al.occurrences})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
