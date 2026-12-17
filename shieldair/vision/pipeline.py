"""Per-camera inference pipeline on the ground station.

    frame ─▶ condition (day / night IR / thermal) ─▶ privacy mask (windows / balconies zeroed)
          ─▶ detector (YOLOv8) ─▶ drop masked, non-security, low-confidence and tiny detections
          ─▶ georeference ─▶ detection profiles ─▶ SecurityEvents

The masked frame is also what callers must record or stream (`FrameResult.frame`),
so private spaces never leave this function unblurred.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ..privacy.masking import CameraPose, PrivacyMasker
from .conditions import DAY, ConditionSettings, LightingClassifier
from .detection import COCO_TO_SECURITY, WEAPON_PREFIX, Detection, SecurityEvent, ground_point
from .profiles import DetectionProfile

log = logging.getLogger(__name__)


class Detector(Protocol):
    def detect(self, frame: np.ndarray, sensor: str = "rgb") -> list[Detection]:
        """Detections with normalised boxes. Labels may be raw model class names."""


@dataclass
class FrameResult:
    frame: np.ndarray                         # privacy-masked frame: the only one to store or stream
    detections: list[Detection]
    events: list[SecurityEvent]
    dropped_private: int = 0
    mask_fraction: float = 0.0
    notes: list[str] = field(default_factory=list)
    condition: str = DAY


class VisionPipeline:
    def __init__(self, detector: Detector, profiles: list[DetectionProfile], *,
                 masker: PrivacyMasker | None = None, drone_id: str | None = None, max_range_m: float = 400.0,
                 conditions: dict[str, ConditionSettings] | None = None,
                 lighting: LightingClassifier | None = None, extra_labels: set[str] | frozenset[str] = frozenset()):
        self.detector = detector
        self.profiles = profiles
        self.masker = masker
        self.drone_id = drone_id
        self.max_range_m = max_range_m
        self.conditions = conditions            # None = no per-condition filtering
        self.lighting = lighting or LightingClassifier()
        # raw model class -> ShieldAir label; weapon classes only when a weapon profile asked for them
        self.label_map = {**COCO_TO_SECURITY, **{c.lower(): WEAPON_PREFIX + c.lower() for c in extra_labels}}

    def process(self, frame: np.ndarray, pose: CameraPose | None, now: float, *, sensor: str = "rgb",
                hour: float | None = None) -> FrameResult:
        h, w = frame.shape[:2]
        condition = self.lighting.classify(frame, sensor)        # measured on the frame, nothing is kept
        settings = self.conditions.get(condition) if self.conditions else None
        mask = None
        if self.masker is not None:
            if pose is None and self.masker.needs_pose:
                # Unknown camera pose: we cannot tell where the windows are, so nothing is processed.
                return FrameResult(np.zeros_like(frame), [], [], mask_fraction=1.0,
                                   notes=["camera pose unknown: frame fully masked"], condition=condition)
            mask = self.masker.mask(pose, w, h)
            frame = self.masker.apply(frame, mask)

        kept: list[Detection] = []
        dropped = 0
        for d in self.detector.detect(frame, sensor):
            label = self.label_map.get(d.label.lower())
            if label is None:
                continue
            if settings is not None:
                if d.confidence < settings.detector_conf:
                    continue
                if min((d.x2 - d.x1) * w, (d.y2 - d.y1) * h) < settings.min_box_px:
                    continue
            d.label, d.sensor, d.condition = label, sensor, condition
            if mask is not None and self.masker.should_drop(mask, d.box):
                dropped += 1
                continue
            if pose is not None:
                d.ground = ground_point(pose, *d.foot, max_range_m=self.max_range_m)
            kept.append(d)

        events: list[SecurityEvent] = []
        for p in self.profiles:
            try:
                for e in p.evaluate(kept, now, hour):
                    e.drone_id = self.drone_id
                    events.append(e)
            except Exception:       # one broken profile must not blind the others
                log.exception("profile %s failed", p.name)
        return FrameResult(frame, kept, events, dropped_private=dropped,
                           mask_fraction=float(mask.mean()) if mask is not None else 0.0, condition=condition)
