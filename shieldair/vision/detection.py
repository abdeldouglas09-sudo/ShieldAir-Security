"""Detections, georeferencing and the security events profiles produce."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import IntEnum

from ..geo import XY
from ..privacy.masking import CameraPose

PERSON = "person"
VEHICLE_LABELS = frozenset({"car", "truck", "bus", "motorcycle", "van"})
# COCO class names a stock YOLOv8 model returns -> ShieldAir label. Anything
# else (animals, furniture, ...) is dropped before the profiles run.
COCO_TO_SECURITY = {"person": PERSON, "car": "car", "truck": "truck", "bus": "bus", "motorcycle": "motorcycle",
                    "bicycle": "bicycle"}
# Weapon labels are never produced by a stock COCO model (it has no gun class). They come from a
# custom fine-tuned model and are kept only when a fixed-camera `weapon` profile asks for them
# (VisionPipeline(extra_labels=...)), always as "weapon:<model class>".
WEAPON_PREFIX = "weapon:"


class Severity(IntEnum):
    INFO = 10
    LOW = 20
    MEDIUM = 30
    HIGH = 40
    CRITICAL = 50


@dataclass
class Detection:
    label: str
    confidence: float
    x1: float          # normalised box, origin top-left
    y1: float
    x2: float
    y2: float
    track_id: int | None = None
    sensor: str = "rgb"                 # "rgb" | "thermal"
    ground: XY | None = None            # site-frame position of the box's foot point
    condition: str = "day"              # "day" | "night" | "thermal" (vision.conditions)

    @property
    def foot(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, self.y2

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


@dataclass
class SecurityEvent:
    # perimeter_intrusion | perimeter_approach | unauthorized_vehicle | crowd_density | crowd_surge | loitering
    # | possible_weapon (fixed cameras only, always review_required)
    kind: str
    severity: Severity
    zone: str
    message: str
    position: XY | None = None
    track_ids: list[int] = field(default_factory=list)
    count: int = 1
    confidence: float = 0.0
    drone_id: str | None = None
    sensor: str = "rgb"
    at: float = 0.0
    condition: str = "day"
    review_required: bool = False       # a person must confirm before anything is dispatched
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)   # normalised, for evidence

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity.name.lower()
        return d


def ground_point(pose: CameraPose, u: float, v: float, max_range_m: float = 400.0) -> XY | None:
    """Site-frame ground point seen at normalised image position (u, v).

    Full 3-D ray / flat-ground intersection (same model as agrishield-core
    geo.project_from_air), valid at nadir and oblique angles.
    """
    if pose.alt_m <= 0.5:
        return None
    p, h = math.radians(pose.pitch_down_deg), math.radians(pose.heading_deg)
    fwd = (math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), -math.sin(p))
    right = (math.cos(h), -math.sin(h), 0.0)
    up = (math.sin(h) * math.sin(p), math.cos(h) * math.sin(p), math.cos(p))
    x = (2 * u - 1) * math.tan(math.radians(pose.hfov_deg) / 2)
    y = (2 * v - 1) * math.tan(math.radians(pose.vfov_deg) / 2)
    ray = [fwd[i] + x * right[i] - y * up[i] for i in range(3)]
    if ray[2] >= -1e-6:
        return None
    s = pose.alt_m / -ray[2]
    east, north = ray[0] * s, ray[1] * s
    if math.hypot(east, north) > max_range_m:
        return None
    return pose.x + east, pose.y + north
