"""Imaging conditions: daytime RGB, night (IR / low light) and thermal.

The same YOLO weights behave differently in each, so every threshold that
matters can be set per condition:

    day       colour video in daylight
    night     a camera's IR night mode (a Tapo switches to greyscale IR video
              after dusk) or very dark colour video
    thermal   a thermal sensor (cameras[].sensor: thermal)

`LightingClassifier` tells day from night on an RGB camera from the frame
itself: IR night video has (almost) no colour, and low-light video is dark.
It switches only after `hold_frames` frames agree, so dusk, headlights or a
passing torch do not flip the thresholds back and forth.

The classifier and the default numbers below are GUESSES until checked on
the site's own day and night footage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DAY, NIGHT, THERMAL = "day", "night", "thermal"
CONDITIONS = (DAY, NIGHT, THERMAL)


def per_condition(value, default: float | None = None) -> dict[str, float]:
    """A float (same for all conditions) or {day:, night:, thermal:} -> a full mapping.

    Conditions left out of a mapping use the `day` value (or `default`)."""
    if value is None:
        value = default
    if isinstance(value, dict):
        unknown = set(value) - set(CONDITIONS)
        if unknown:
            raise ValueError(f"unknown conditions {sorted(unknown)} (use {', '.join(CONDITIONS)})")
        base = value.get(DAY, default)
        out = {c: value.get(c, base) for c in CONDITIONS}
        if any(v is None for v in out.values()):
            raise ValueError("per-condition value needs at least a 'day' entry")
        return {c: float(v) for c, v in out.items()}
    if value is None:
        raise ValueError("missing value")
    return {c: float(value) for c in CONDITIONS}


@dataclass
class ConditionSettings:
    """Detector-side settings for one condition."""

    detector_conf: float = 0.25        # detections below this are dropped before any profile
    min_box_px: float = 0.0            # smaller boxes (shorter side, pixels) are dropped: noise, insects, glare


# min_box_px defaults to 0 (off): from a drone at patrol altitude a distant person can be only a few
# pixels tall. Raise it per site for fixed cameras where tiny boxes are insects / rain in the IR light.
DEFAULT_SETTINGS = {DAY: ConditionSettings(0.25, 0.0), NIGHT: ConditionSettings(0.30, 0.0),
                    THERMAL: ConditionSettings(0.25, 0.0)}


class LightingClassifier:
    """Day / night for an RGB camera, with hysteresis. Thermal sensors are always `thermal`."""

    def __init__(self, *, ir_chroma_max: float = 6.0, dark_luma_max: float = 40.0, hold_frames: int = 10,
                 fixed: str | None = None):
        if fixed is not None and fixed not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        self.ir_chroma_max = ir_chroma_max      # mean channel spread below this = monochrome IR video
        self.dark_luma_max = dark_luma_max      # mean brightness (0-255) below this = low light
        self.hold_frames = max(1, int(hold_frames))
        self.fixed = fixed
        self.current: str | None = None
        self._candidate: str | None = None
        self._count = 0

    @staticmethod
    def measure(frame: np.ndarray) -> tuple[float, float]:
        """(mean channel spread, mean brightness) on a subsampled copy of the frame."""
        small = frame[::8, ::8]
        if small.ndim == 2 or small.shape[2] == 1:
            return 0.0, float(small.mean())
        s = small[:, :, :3].astype(np.int16)
        chroma = float((s.max(axis=2) - s.min(axis=2)).mean())
        return chroma, float(s.mean())

    def raw(self, frame: np.ndarray) -> str:
        chroma, luma = self.measure(frame)
        return NIGHT if chroma <= self.ir_chroma_max or luma <= self.dark_luma_max else DAY

    def classify(self, frame: np.ndarray, sensor: str = "rgb") -> str:
        if sensor == THERMAL:
            return THERMAL
        if self.fixed is not None:
            return self.fixed
        seen = self.raw(frame)
        if self.current is None:
            self.current = seen
        elif seen == self.current:
            self._candidate, self._count = None, 0
        else:
            if seen != self._candidate:
                self._candidate, self._count = seen, 0
            self._count += 1
            if self._count >= self.hold_frames:
                self.current, self._candidate, self._count = seen, None, 0
        return self.current
