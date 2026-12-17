"""Alert evidence: privacy-masked snapshot, short clip and metadata per alert.

    <dir>/<alert id>/snapshot.jpg   annotated frame at the moment the alert was raised
    <dir>/<alert id>/clip.mp4       pre_s seconds before + post_s seconds after it
    <dir>/<alert id>/meta.json      what, where, when, which camera / condition / confidence

Only `FrameResult` objects are accepted, and only their `frame` is written:
that is the privacy-masked frame (windows, balconies, neighbours, sky already
blacked out by the pipeline), so evidence never holds private pixels. The
pre-alert buffer is kept JPEG-encoded in memory and is never written unless an
alert starts. Evidence stays on the ground station: alerts carry only the paths.

Retention is the operator's job (delete per the site's policy); nothing here
uploads anything.
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .pipeline import FrameResult

log = logging.getLogger(__name__)


@dataclass
class _Clip:
    alert_id: str
    until: float
    writer: object
    size: tuple[int, int]
    frames: int = 0


@dataclass
class EvidenceRecorder:
    root: Path | str
    pre_s: float = 5.0
    post_s: float = 5.0
    clip: bool = True
    camera: str | None = None
    site: str | None = None
    jpeg_quality: int = 85
    _buf: deque = field(default_factory=deque, init=False, repr=False)   # (t, jpeg bytes)
    _open: list[_Clip] = field(default_factory=list, init=False, repr=False)
    _fps: float = field(default=0.0, init=False, repr=False)
    _last_t: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    # ── frames ────────────────────────────────────────────────────────────────

    def add(self, t: float, result: FrameResult) -> None:
        """Every processed frame: buffer it, and feed clips that are still recording."""
        from .live import _cv2, annotate

        cv2 = _cv2()
        img = annotate(result)
        if self._last_t is not None and t > self._last_t:
            inst = 1.0 / (t - self._last_t)
            self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
        self._last_t = t
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if ok:
            self._buf.append((t, jpg.tobytes()))
        while self._buf and t - self._buf[0][0] > self.pre_s:
            self._buf.popleft()
        for c in list(self._open):
            if img.shape[1::-1] == c.size:
                c.writer.write(img)
                c.frames += 1
            if t >= c.until:
                self._finish(c)

    # ── alerts ────────────────────────────────────────────────────────────────

    def start(self, alert_id: str, t: float, meta: dict) -> list[str]:
        """Write the snapshot + metadata now and start the clip. Returns the evidence paths."""
        from .live import _cv2

        cv2 = _cv2()
        if not self._buf:
            return []
        d = self.root / _safe(alert_id)
        d.mkdir(parents=True, exist_ok=True)
        last = cv2.imdecode(np.frombuffer(self._buf[-1][1], np.uint8), cv2.IMREAD_COLOR)
        snap = d / "snapshot.jpg"
        snap.write_bytes(self._buf[-1][1])
        refs = [str(snap)]
        if self.clip:
            h, w = last.shape[:2]
            fps = min(max(self._fps or 10.0, 1.0), 60.0)
            path = d / "clip.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if writer.isOpened():
                c = _Clip(alert_id, t + self.post_s, writer, (w, h))
                for _, jpg in self._buf:
                    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None and img.shape[1::-1] == c.size:
                        writer.write(img)
                        c.frames += 1
                self._open.append(c)
                refs.append(str(path))
            else:
                log.warning("cannot write evidence clip %s", path)
        now = datetime.now(timezone.utc)
        doc = {"alert_id": alert_id, "site": self.site, "camera": self.camera, "stream_t": round(t, 3),
               "recorded_at_utc": now.isoformat(timespec="seconds"), "recorded_at_unix": round(time.time(), 3),
               "privacy_masked": True, "pre_s": self.pre_s, "post_s": self.post_s if self.clip else 0,
               "files": [Path(r).name for r in refs] + ["meta.json"], **meta}
        (d / "meta.json").write_text(json.dumps(doc, indent=2, default=str))
        refs.append(str(d / "meta.json"))
        return refs

    def close(self) -> None:
        for c in list(self._open):
            self._finish(c)

    def _finish(self, c: _Clip) -> None:
        try:
            c.writer.release()
        finally:
            self._open.remove(c)


def _safe(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name) or "alert"
