"""Run the security detector on live or recorded video, with privacy masking.

Sources:

    clip.mp4 / clip.mkv          local file (timestamps follow the video, so dwell
                                 rules behave as they did on the day)
    rtsp://user:pass@host/...    IP camera, e.g. TP-Link Tapo: stream1 (main) or
                                 stream2 (sub stream, lighter for CPU inference)
    0, 1, ...                    local webcam index

`${VAR}` in a source is replaced from the environment, so camera passwords stay
out of config files and shell history. URLs are always logged with the
password removed.

RTSP is read on a background thread that keeps only the newest frame, so a
slow detector skips frames instead of falling behind real time, and the
stream is reopened with backoff when it drops. RTSP goes over TCP by default
(no smeared frames on lossy Wi-Fi).

Only the privacy-masked frame ever leaves `run_detection`: that is what the
preview window shows and what the optional output video records.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator
from urllib.parse import urlsplit, urlunsplit

import numpy as np

from ..privacy.masking import CameraPose
from .detection import WEAPON_PREFIX, Severity
from .pipeline import FrameResult, VisionPipeline

log = logging.getLogger(__name__)

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env(source: str) -> str:
    def repl(m: re.Match) -> str:
        name = m.group(1)
        if name not in os.environ:
            raise KeyError(f"environment variable {name} is not set")
        return os.environ[name]

    return _ENV.sub(repl, source)


def redact_url(source: str) -> str:
    """Source string safe for logs: the password (and user) of a URL removed."""
    parts = urlsplit(source)
    if not parts.scheme or "@" not in parts.netloc:
        return source
    host = parts.netloc.rsplit("@", 1)[1]
    return urlunsplit((parts.scheme, f"***@{host}", parts.path, parts.query, parts.fragment))


def _cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise RuntimeError("video input needs OpenCV: pip install opencv-python-headless") from exc
    return cv2


class FrameSource:
    """Iterate (timestamp_s, BGR frame) from a file, RTSP stream or webcam."""

    def __init__(self, source: str, *, reconnect: bool = True, max_reconnect_s: float = 30.0,
                 capture_factory: Callable[[object], object] | None = None, sleep=time.sleep):
        self.raw = expand_env(source)
        self.label = redact_url(source)
        self.is_stream = self.raw.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))
        self.is_device = self.raw.isdigit()
        self.reconnect = reconnect and (self.is_stream or self.is_device)
        self.max_reconnect_s = max_reconnect_s
        self._factory = capture_factory
        self._sleep = sleep
        self.fps: float = 0.0
        self.frames_read = 0
        self.reconnects = 0

    def _open(self):
        if self._factory is not None:
            return self._factory(self.raw)
        cv2 = _cv2()
        if self.is_stream:
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
            return cv2.VideoCapture(self.raw, cv2.CAP_FFMPEG)
        return cv2.VideoCapture(int(self.raw) if self.is_device else self.raw)

    def _fps(self, cap) -> float:
        try:
            fps = float(cap.get(5))           # cv2.CAP_PROP_FPS
        except Exception:
            fps = 0.0
        return fps if 0 < fps < 240 else 0.0

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        if self.is_stream or self.is_device:
            yield from self._live()
        else:
            yield from self._file()

    def _file(self):
        cap = self._open()
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video {self.label}")
        self.fps = self._fps(cap) or 25.0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                t = self.frames_read / self.fps
                self.frames_read += 1
                yield t, frame
        finally:
            cap.release()

    def _live(self):
        latest: dict[str, object] = {"frame": None, "seq": 0}
        cond = threading.Condition()
        stop = threading.Event()
        failed: list[str] = []

        def reader() -> None:
            backoff = 1.0
            while not stop.is_set():
                try:
                    cap = self._open()
                    opened = cap.isOpened()
                except Exception as exc:          # a bad URL or driver error must not kill the reader silently
                    log.warning("opening %s failed: %s", self.label, exc)
                    cap, opened = None, False
                if not opened:
                    if not self.reconnect:
                        failed.append("open")
                        break
                    log.warning("cannot open %s, retrying in %.0f s", self.label, backoff)
                    self._sleep(backoff)
                    backoff = min(backoff * 2, self.max_reconnect_s)
                    self.reconnects += 1
                    continue
                self.fps = self._fps(cap)
                backoff = 1.0
                while not stop.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    with cond:
                        latest["frame"], latest["seq"] = frame, latest["seq"] + 1
                        cond.notify_all()
                cap.release()
                if stop.is_set() or not self.reconnect:
                    failed.append("eof")
                    break
                log.warning("stream %s dropped, reconnecting", self.label)
                self.reconnects += 1
            with cond:
                cond.notify_all()

        th = threading.Thread(target=reader, name="frame-reader", daemon=True)
        th.start()
        seen = 0
        try:
            while True:
                with cond:
                    while latest["seq"] == seen and not failed:
                        cond.wait(1.0)
                    if latest["seq"] == seen and failed:
                        if failed[0] == "open" and not self.frames_read:
                            raise RuntimeError(f"cannot open stream {self.label}")
                        return
                    seen = int(latest["seq"])
                    frame = latest["frame"]
                self.frames_read += 1
                yield time.monotonic(), frame
        finally:
            stop.set()
            th.join(timeout=2)


@dataclass
class RunStats:
    frames: int = 0
    processed: int = 0
    detections: int = 0
    events: int = 0
    dropped_private: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)
    by_condition: dict[str, int] = field(default_factory=dict)     # processed frames per day / night / thermal
    seconds: float = 0.0

    @property
    def fps(self) -> float:
        return self.processed / self.seconds if self.seconds > 0 else 0.0


SEVERITY_BGR = {Severity.INFO: (200, 200, 200), Severity.LOW: (0, 200, 255), Severity.MEDIUM: (0, 140, 255),
                Severity.HIGH: (0, 0, 255), Severity.CRITICAL: (255, 0, 255)}


def annotate(result: FrameResult) -> np.ndarray:
    """Masked frame with boxes, labels and the frame's events drawn on it."""
    cv2 = _cv2()
    img = result.frame
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        img = img.copy()
    h, w = img.shape[:2]
    for d in result.detections:
        p1, p2 = (int(d.x1 * w), int(d.y1 * h)), (int(d.x2 * w), int(d.y2 * h))
        color = (0, 0, 255) if d.label.startswith(WEAPON_PREFIX) else (0, 255, 0)
        cv2.rectangle(img, p1, p2, color, 2)
        tag = f"{d.label} {d.confidence:.2f}" + (f" #{d.track_id}" if d.track_id is not None else "")
        cv2.putText(img, tag, (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    for i, e in enumerate(result.events[:6]):
        cv2.putText(img, f"[{e.severity.name}] {e.message}", (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    SEVERITY_BGR[e.severity], 1)
    cv2.putText(img, f"{result.condition}  privacy mask {result.mask_fraction * 100:.0f}%", (8, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


class VideoSink:
    """Writes annotated, privacy-masked frames to a video file."""

    def __init__(self, path: str, fps: float):
        self.path, self.fps = path, fps
        self._w = None

    def write(self, img: np.ndarray) -> None:
        cv2 = _cv2()
        if self._w is None:
            h, w = img.shape[:2]
            self._w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps or 15.0, (w, h))
            if not self._w.isOpened():
                raise RuntimeError(f"cannot write {self.path}")
        self._w.write(img)

    def close(self) -> None:
        if self._w is not None:
            self._w.release()


def run_detection(source: FrameSource, pipeline: VisionPipeline, pose: CameraPose | None, *,
                  sensor: str = "rgb", every: int = 1, max_frames: int | None = None,
                  hour: Callable[[], float | None] = lambda: None, sink: VideoSink | None = None,
                  show: bool = False, on_event: Callable[[dict], None] | None = None,
                  pose_fn: Callable[[float], CameraPose | None] | None = None,
                  on_result: Callable[[float, FrameResult], None] | None = None) -> RunStats:
    """Process frames until the source ends, max_frames is reached or q/Esc is pressed."""
    stats = RunStats()
    started = time.monotonic()
    every = max(1, every)
    try:
        for t, frame in source:
            stats.frames += 1
            if max_frames is not None and stats.frames > max_frames:
                break
            if (stats.frames - 1) % every:
                continue
            p = pose_fn(t) if pose_fn is not None else pose
            res = pipeline.process(frame, p, t, sensor=sensor, hour=hour())
            stats.processed += 1
            stats.detections += len(res.detections)
            stats.dropped_private += res.dropped_private
            stats.by_condition[res.condition] = stats.by_condition.get(res.condition, 0) + 1
            if on_result is not None:
                on_result(t, res)            # alerts + evidence (service.CameraRunner)
            for e in res.events:
                stats.events += 1
                stats.by_kind[e.kind] = stats.by_kind.get(e.kind, 0) + 1
                if on_event is not None:
                    on_event({"t": round(t, 2), **e.to_dict()})
            if sink is not None or show:
                img = annotate(res)
                if sink is not None:
                    sink.write(img)
                if show:
                    cv2 = _cv2()
                    cv2.imshow("ShieldAir (privacy-masked)", img)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
    finally:
        stats.seconds = time.monotonic() - started
        if sink is not None:
            sink.close()
        if show:
            try:
                _cv2().destroyAllWindows()
            except Exception:
                pass
    return stats


def jsonl_writer(path: str | None) -> Callable[[dict], None]:
    """Event callback: print JSON lines to stdout, and append them to `path` if given."""
    fh = open(path, "a", encoding="utf-8") if path else None

    def write(ev: dict) -> None:
        line = json.dumps(ev, separators=(",", ":"))
        print(line, flush=True)
        if fh is not None:
            fh.write(line + "\n")
            fh.flush()

    return write
