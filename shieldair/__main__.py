"""Command line.

    python -m shieldair check  config/site_profile.yaml        validate, print coverage + ArduPilot battery params
    python -m shieldair plan   config/site_profile.yaml --hours 8
    python -m shieldair sim    config/examples/apartment.yaml --minutes 120 --hour 14
    python -m shieldair detect config/site_profile.yaml --camera gate-tapo --show
    python -m shieldair detect --source clip.mp4 --out masked.mp4      (no site: detections only)
    python -m shieldair detect site.yaml --camera gate-tapo --alerts     (send signed alerts + save evidence)
    python -m shieldair review site.yaml --list                          (alerts waiting for a person)
    python -m shieldair review site.yaml <alert id> --confirm --by guard-7 --reason "gun visible in clip"
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from .config import ConfigError, SiteConfig, load_site
from .flight.energy import ardupilot_battery_params
from .fleet.coverage import plan_coverage
from .fleet.rotation import build_shift_plan


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="shieldair")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("check", "plan", "sim"):
        sp = sub.add_parser(name)
        sp.add_argument("config")
        if name == "plan":
            sp.add_argument("--hours", type=float, default=8.0, help="shift length")
        if name == "sim":
            sp.add_argument("--minutes", type=float, default=90.0, help="simulated minutes")
            sp.add_argument("--hour", type=float, default=14.0, help="local hour of day")
    d = sub.add_parser("detect", help="run the security detector on a video file or RTSP stream")
    d.add_argument("config", nargs="?", help="site profile (masks, profiles, cameras)")
    d.add_argument("--camera", help="camera name from the site profile's cameras: section")
    d.add_argument("--source", help="video file, rtsp://... URL (${ENV} allowed) or webcam index; overrides --camera")
    d.add_argument("--model", default="yolov8n.pt", help="YOLOv8 weights for RGB")
    d.add_argument("--thermal-model", help="separate weights for thermal video")
    d.add_argument("--sensor", choices=["rgb", "thermal"], help="default: the camera's sensor, else rgb")
    d.add_argument("--weapon-model", help="custom weights with weapon classes, for the camera's weapon profiles")
    d.add_argument("--conf", type=float, help="detector floor (default: lowest vision.conditions detector_conf)")
    d.add_argument("--condition", choices=["auto", "day", "night", "thermal"], default="auto",
                   help="force day / night / thermal thresholds instead of detecting them from the frame")
    d.add_argument("--alerts", action="store_true",
                   help="send alerts to the site's notification channels (signed webhooks); default: print only")
    d.add_argument("--evidence", help="save masked snapshots / clips / metadata per alert here "
                                      "(default: the site's evidence.dir)")
    d.add_argument("--no-evidence", action="store_true", help="do not save evidence")
    d.add_argument("--imgsz", type=int, default=960)
    d.add_argument("--device", help="cpu, 0, cuda:0, mps ...")
    d.add_argument("--every", type=int, default=1, help="process every Nth frame (files)")
    d.add_argument("--max-frames", type=int)
    d.add_argument("--out", help="write the annotated, privacy-masked video here (.mp4)")
    d.add_argument("--events", help="also append events as JSON lines to this file")
    d.add_argument("--show", action="store_true", help="preview window (masked); q / Esc to quit")
    d.add_argument("--hour", type=float, help="local hour for armed / quiet hours (default: now in site timezone)")
    d.add_argument("--allow-clip-replay", action="store_true",
                   help="let a weapon camera's profile run on a local file / webcam (--source) for testing; "
                        "substreams are still refused and replays cannot be combined with --alerts")
    d.add_argument("--review", action="store_true",
                   help="start the signed operator review endpoint (always on with --alerts)")
    d.add_argument("--review-listen", help="host:port for the review endpoint (default: notifications.review.listen)")

    r = sub.add_parser("review", help="confirm or reject an alert waiting for human review (possible weapon)")
    r.add_argument("config", help="site profile (notifications.review: listen + secret_env)")
    r.add_argument("alert_id", nargs="?")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--confirm", action="store_true", help="threat confirmed: dispatch channels get it")
    g.add_argument("--reject", action="store_true", help="false detection: close it, never dispatched")
    g.add_argument("--list", action="store_true", help="list alerts pending review")
    r.add_argument("--by", help="operator id (recorded in the audit log)")
    r.add_argument("--reason", help="why (recorded in the audit log)")
    r.add_argument("--url", help="review endpoint (default: http://<notifications.review.listen>)")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        if a.command == "detect":
            return _detect(a)
        if a.command == "review":
            return _review(a)
        cfg = load_site(a.config)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    cov = plan_coverage(len(cfg.drones), cfg.spec, spares=cfg.spares, max_stations=cfg.max_stations)
    print(f"site {cfg.name} ({cfg.site_type}): {len(cfg.drones)} drones, {cov.drones_per_station} drones per "
          f"continuous station -> {cov.continuous_stations} continuous station(s)"
          f"{' (intermittent coverage only)' if cov.intermittent else ''}")
    s = cfg.spec
    print(f"battery: {s.cells}S {s.capacity_mah:.0f} mAh, handoff {s.handoff_pct:.0f}%, return {s.return_pct:.0f}%, "
          f"land reserve {s.land_reserve_pct:.0f}%, ~{s.usable_flight_min:.1f} min airborne per sortie")
    if a.command == "check":
        print("ArduPilot battery failsafe (below ShieldAir's levels):")
        for k, v in ardupilot_battery_params(s).items():
            print(f"  {k} = {v:g}")
        for c in cfg.cameras:
            print(f"camera {c.name}: {c.sensor}, {'pose set' if c.pose else 'no pose'}, "
                  f"{'privacy masked' if c.masker else 'NO privacy mask'}")
        return 0

    from .service import build_stations    # imports the flight stack

    stations = build_stations(cfg, getattr(a, "hour", None))
    print("stations:", ", ".join(f"{st.name} ({len(st.loop)} pts)" for st in stations) or "none")
    if a.command == "plan":
        plan = build_shift_plan([d.id for d in cfg.drones], [st.name for st in stations], cfg.spec,
                                start_s=0, end_s=a.hours * 3600)
        for so in plan.sorties:
            print(f"  {so.drone:>8} -> {so.station:<14} launch {so.launch_s / 60:6.1f} min, "
                  f"on station {so.on_station_s / 60:6.1f}-{so.leave_s / 60:6.1f} min")
        for st in stations:
            print(f"  coverage {st.name}: {plan.coverage(st.name) * 100:.1f}%")
        return 0
    return _sim(cfg, a)


def _sim(cfg: SiteConfig, a) -> int:
    from .notifications.channels import MemoryChannel
    from .service import SecurityOperations, build_vehicles

    if any(d.type != "sim" for d in cfg.drones):
        print("sim needs a config whose drones are all type: sim", file=sys.stderr)
        return 2
    sink = MemoryChannel("memory")
    ops = SecurityOperations(cfg, channels=[sink], vehicles=build_vehicles(cfg, local_hour=lambda: a.hour))
    t, dt = 0.0, 1.0
    while t < a.minutes * 60:
        for v in ops.vehicles.values():
            v.step(dt)
        ops.step(t, a.hour)
        t += dt
        if int(t) % 600 == 0:
            st = ops.fleet.status()
            print(f"t={t / 60:5.0f} min  uncovered={st['uncovered']}  "
                  + " ".join(f"{d['id']}:{d['state']}" for d in st["drones"]))
    print(f"alerts: {len(ops.router.alerts)}")
    for al in ops.router.alerts.values():
        print(f"  [{al.severity.name}] {al.kind} {al.zone}: {al.message} (x{al.occurrences})")
    return 0


def _detect(a) -> int:
    from .notifications.channels import MemoryChannel
    from .service import CameraRunner, build_camera_pipeline, build_recorder, build_review_server, build_router
    from .vision import live
    from .vision.conditions import LightingClassifier
    from .vision.pipeline import VisionPipeline
    from .vision.profiles import WeaponProfile, weapon_labels
    from .vision.yolo import CombinedDetector, YoloDetector

    cfg = load_site(a.config) if a.config else None
    cam = cfg.camera(a.camera) if (cfg and a.camera) else None
    if a.camera and cfg is None:
        raise ConfigError("--camera needs a site profile")
    if (a.alerts or a.evidence) and cfg is None:
        raise ConfigError("--alerts / --evidence need a site profile")
    source = a.source or (cam.source if cam else None)
    if not source:
        raise ConfigError("give --source, or a site profile and --camera")
    sensor = a.sensor or (cam.sensor if cam else "rgb")
    pose = cam.pose if cam else None
    weights = {"rgb": a.model, "thermal": a.thermal_model or a.model}
    conf = a.conf if a.conf is not None else (min(c.detector_conf for c in cfg.conditions.values()) if cfg else 0.25)
    detector = YoloDetector(weights, conf=conf, imgsz=a.imgsz, device=a.device)

    if cfg is not None:
        # Placeholder detector first: the weapon profiles decide which extra classes to keep.
        pipeline = build_camera_pipeline(cfg, cam, detector)
        wl = weapon_labels(pipeline.profiles)
        if wl and a.weapon_model:
            detector = CombinedDetector([detector, YoloDetector(a.weapon_model, conf=conf, imgsz=a.imgsz,
                                                                device=a.device, extra_labels=wl, only_extra=True,
                                                                track_id_offset=1_000_000)])
            pipeline.detector = detector
        elif wl:
            print(f"warning: weapon profile(s) for this camera need --weapon-model (classes {sorted(wl)}); "
                  "stock COCO weights have no gun class, so they stay quiet", file=sys.stderr)
        if a.weapon_model and not wl:
            print("warning: --weapon-model given but no weapon profile lists this camera; ignored", file=sys.stderr)
        if a.condition != "auto":
            pipeline.lighting = LightingClassifier(fixed=a.condition, **cfg.lighting)
    else:
        pipeline = VisionPipeline(detector, [], lighting=LightingClassifier(
            fixed=None if a.condition == "auto" else a.condition))
    if pipeline.masker is None:
        print("warning: no privacy masks configured for this source", file=sys.stderr)
    if pipeline.profiles and pose is None:
        print("warning: no camera pose: detections cannot be placed on the site map, zone profiles stay quiet",
              file=sys.stderr)

    runner = None
    if cfg is not None:
        router = build_router(cfg) if a.alerts else build_router(cfg, [MemoryChannel("local")])
        recorder = None if a.no_evidence else build_recorder(cfg, cam.name if cam else "source", a.evidence)
        runner = CameraRunner(router, recorder, meta={"model": weights[sensor], "weapon_model": a.weapon_model})
        print(f"alerts: {'sent to ' + ', '.join(router.channels) if a.alerts else 'local only (add --alerts to send)'}"
              f"; evidence: {recorder.root if recorder else 'off'}", file=sys.stderr)

    if cfg is not None and any(isinstance(p, WeaponProfile) for p in pipeline.profiles):
        _check_weapon_source(source, a)

    review_srv = None
    if runner is not None and (a.alerts or a.review):
        review_srv = build_review_server(cfg, runner.router, a.review_listen)
        if review_srv is None and a.review:
            raise ConfigError("--review needs notifications.review (listen, secret_env) in the site profile")
        if review_srv is not None:
            review_srv.start()
            print(f"review endpoint: {review_srv.url} (shieldair review {a.config} --list)", file=sys.stderr)

    tz = ZoneInfo(cfg.timezone) if cfg else None

    def hour():
        if a.hour is not None:
            return a.hour
        n = datetime.now(tz)
        return n.hour + n.minute / 60

    try:
        src = live.FrameSource(source)
    except KeyError as exc:
        raise ConfigError(str(exc)) from exc
    print(f"source {src.label} ({sensor}), model {weights[sensor]}", file=sys.stderr)
    sink = live.VideoSink(a.out, 0) if a.out else None
    try:
        stats = live.run_detection(src, pipeline, pose, sensor=sensor, every=a.every, max_frames=a.max_frames,
                                   hour=hour, sink=_SinkFps(sink, src, a.every) if sink else None, show=a.show,
                                   on_event=live.jsonl_writer(a.events), on_result=runner)
    finally:
        if runner is not None:
            runner.close()
        if review_srv is not None:
            review_srv.close()
    print(f"frames {stats.frames}, processed {stats.processed} ({stats.fps:.1f}/s), detections {stats.detections}, "
          f"dropped as private {stats.dropped_private}, events {stats.events} {stats.by_kind}, "
          f"conditions {stats.by_condition}", file=sys.stderr)
    if runner is not None:
        print(f"alerts {runner.alerts_created}", file=sys.stderr)
        for al in runner.router.alerts.values():
            review = f" review={al.review}" if al.review != "none" else ""
            print(f"  [{al.severity.name}] {al.id} {al.kind} {al.zone}: {al.message} (x{al.occurrences}){review}"
                  + (f" evidence {os.path.dirname(al.evidence[0])}" if al.evidence else ""), file=sys.stderr)
    return 0


def _check_weapon_source(source: str, a) -> None:
    """Weapon profiles run only on a close camera's main stream. A local clip or webcam is allowed
    for testing with --allow-clip-replay (never with --alerts); substreams never."""
    from urllib.parse import urlsplit

    from .config import main_stream_problem
    from .vision.live import expand_env

    try:
        expanded = expand_env(source)
    except KeyError as exc:
        raise ConfigError(str(exc)) from exc
    problem = main_stream_problem(expanded)
    if problem is None:
        return
    is_stream = urlsplit(expanded).scheme.lower() in ("rtsp", "rtsps", "http", "https")
    if a.allow_clip_replay and not is_stream:
        if a.alerts:
            raise ConfigError("--allow-clip-replay cannot be combined with --alerts: replays never page anyone")
        print("warning: clip replay on a weapon camera: local test only", file=sys.stderr)
        return
    hint = "" if is_stream else " (pass --allow-clip-replay to test a local clip)"
    raise ConfigError(f"weapon detection runs only on a camera's main stream: source {problem}{hint}")


def _review(a) -> int:
    from .comms.signing import SignatureError
    from .notifications.review import DEFAULT_LISTEN, list_pending, send_review

    cfg = load_site(a.config)
    rv = cfg.notifications.get("review") or {}
    if not rv.get("secret_env"):
        raise ConfigError("notifications.review.secret_env is not set in the site profile")
    secret = os.environ.get(rv["secret_env"], "")
    if not secret:
        raise ConfigError(f"env var {rv['secret_env']} not set")
    url = a.url or f"http://{rv.get('listen', DEFAULT_LISTEN)}"
    try:
        if a.list:
            status, body = list_pending(url, secret.encode())
            if status == 200:
                for al in body["pending"]:
                    print(f"{al['id']}  [{al['severity']}] {al['kind']} @ {al['zone']}: {al['message']}"
                          + (f"  evidence {os.path.dirname(al['evidence'][0])}" if al.get("evidence") else ""))
                if not body["pending"]:
                    print("no alerts pending review")
                return 0
        else:
            if not a.alert_id or not a.by or not a.reason:
                print("give the alert id, --by <operator id> and --reason", file=sys.stderr)
                return 2
            status, body = send_review(url, secret.encode(), a.alert_id, "confirm" if a.confirm else "reject",
                                       a.by, a.reason)
            if status == 200:
                al = body["alert"]
                print(f"{al['id']} {al['review']} by {al['reviewed_by']}"
                      + ("; dispatch channels notified" if al["review"] == "confirmed" else "; closed, not dispatched"))
                return 0
    except (OSError, SignatureError) as exc:
        print(f"review endpoint {url} unreachable: {exc}", file=sys.stderr)
        return 1
    print(f"refused ({status}): {body.get('error')}", file=sys.stderr)
    return 1


class _SinkFps:
    """Opens the output video at the source's real frame rate (known only once it is read)."""

    def __init__(self, sink, src, every: int):
        self.sink, self.src, self.every = sink, src, max(1, every)

    def write(self, img) -> None:
        if not self.sink.fps:
            self.sink.fps = (self.src.fps or 15.0) / self.every
        self.sink.write(img)

    def close(self) -> None:
        self.sink.close()


if __name__ == "__main__":
    raise SystemExit(main())
