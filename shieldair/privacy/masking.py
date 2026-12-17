"""Privacy-aware framing: black out windows and balconies in every frame.

Each residential facade is a vertical rectangle in the world: a base line on
the ground (two local-frame points) between two heights. For every frame the
facades are projected through the drone camera (pinhole model, camera pose
from telemetry + gimbal) and the covered pixels are zeroed *before* the frame
reaches the detector, the recorder or the live stream, so private spaces are
never processed or stored.

Detections that fall mostly inside the mask are dropped as well, so a person
standing on a balcony can never raise an alert or be tracked.

Masks are deliberately conservative: `margin_px` grows every polygon so small
pose / GPS errors do not expose the edge of a window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geo import XY

NEAR_M = 0.5


@dataclass(frozen=True)
class CameraPose:
    """Camera position in the site frame and its orientation."""

    x: float
    y: float
    alt_m: float
    heading_deg: float          # where the camera looks, compass degrees
    pitch_down_deg: float       # below the horizon; 90 = nadir
    hfov_deg: float = 70.0
    vfov_deg: float = 45.0


@dataclass(frozen=True)
class FacadeMask:
    """A wall with windows / balconies: ground line a-b, from bottom_m to top_m."""

    name: str
    a: XY
    b: XY
    bottom_m: float = 0.0
    top_m: float = 30.0

    def corners(self) -> list[tuple[float, float, float]]:
        (ax, ay), (bx, by) = self.a, self.b
        return [(ax, ay, self.bottom_m), (bx, by, self.bottom_m), (bx, by, self.top_m), (ax, ay, self.top_m)]


def _camera_axes(pose: CameraPose):
    h, p = math.radians(pose.heading_deg), math.radians(pose.pitch_down_deg)
    fwd = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), -math.sin(p)])
    right = np.array([math.cos(h), -math.sin(h), 0.0])
    up = np.cross(right, fwd)
    return fwd, right, up


def _to_camera(pose: CameraPose, pts: list[tuple[float, float, float]]) -> np.ndarray:
    """World (east, north, up) -> camera (right, down, forward)."""
    fwd, right, up = _camera_axes(pose)
    rel = np.asarray(pts, dtype=float) - np.array([pose.x, pose.y, pose.alt_m])
    return np.stack([rel @ right, -(rel @ up), rel @ fwd], axis=1)


def _clip_near(poly: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman clip of a camera-space polygon against z >= NEAR_M."""
    out = []
    n = len(poly)
    for i in range(n):
        cur, nxt = poly[i], poly[(i + 1) % n]
        cin, nin = cur[2] >= NEAR_M, nxt[2] >= NEAR_M
        if cin:
            out.append(cur)
        if cin != nin:
            t = (NEAR_M - cur[2]) / (nxt[2] - cur[2])
            out.append(cur + t * (nxt - cur))
    return np.array(out) if out else np.zeros((0, 3))


def project_polygon(pose: CameraPose, pts: list[tuple[float, float, float]], width: int, height: int) -> np.ndarray:
    """Pixel polygon (N x 2) of a world polygon, clipped to what is in front of the camera."""
    cam = _clip_near(_to_camera(pose, pts))
    if len(cam) < 3:
        return np.zeros((0, 2))
    fx = (width / 2) / math.tan(math.radians(pose.hfov_deg) / 2)
    fy = (height / 2) / math.tan(math.radians(pose.vfov_deg) / 2)
    u = width / 2 + fx * cam[:, 0] / cam[:, 2]
    v = height / 2 + fy * cam[:, 1] / cam[:, 2]
    # Keep far-off-screen vertices finite for the rasteriser.
    lim = 4 * max(width, height)
    return np.clip(np.stack([u, v], axis=1), -lim, lim)


def _fill_polygon(mask: np.ndarray, poly: np.ndarray) -> None:
    """Rasterise a polygon into a bool mask (even-odd rule, pixel centres)."""
    h, w = mask.shape
    x0, y0 = max(0, int(math.floor(poly[:, 0].min()))), max(0, int(math.floor(poly[:, 1].min())))
    x1, y1 = min(w, int(math.ceil(poly[:, 0].max())) + 1), min(h, int(math.ceil(poly[:, 1].max())) + 1)
    if x0 >= x1 or y0 >= y1:
        return
    ys, xs = np.mgrid[y0:y1, x0:x1]
    px, py = xs + 0.5, ys + 0.5
    inside = np.zeros(px.shape, dtype=bool)
    n = len(poly)
    for i in range(n):
        (xi, yi), (xj, yj) = poly[i], poly[i - 1]
        if yi == yj:
            continue
        crosses = (yi > py) != (yj > py)
        x_at = (xj - xi) * (py - yi) / (yj - yi) + xi
        inside ^= crosses & (px < x_at)
    mask[y0:y1, x0:x1] |= inside


def _grow(poly: np.ndarray, margin: float) -> np.ndarray:
    if margin <= 0 or len(poly) == 0:
        return poly
    c = poly.mean(axis=0)
    d = poly - c
    r = np.linalg.norm(d, axis=1, keepdims=True)
    return c + d * (1 + margin / np.maximum(r, 1e-6))


class PrivacyMasker:
    def __init__(self, facades: list[FacadeMask], *, margin_px: float = 12.0, drop_overlap: float = 0.5):
        self.facades = list(facades)
        self.margin_px = margin_px
        self.drop_overlap = drop_overlap

    def mask(self, pose: CameraPose, width: int, height: int) -> np.ndarray:
        """Bool mask (height x width), True where the frame must be blacked out."""
        m = np.zeros((height, width), dtype=bool)
        for f in self.facades:
            poly = project_polygon(pose, f.corners(), width, height)
            if len(poly) >= 3:
                _fill_polygon(m, _grow(poly, self.margin_px))
        return m

    @staticmethod
    def apply(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Copy of `frame` (H x W or H x W x C, any dtype) with masked pixels zeroed."""
        if frame.shape[:2] != mask.shape:
            raise ValueError("mask and frame sizes differ")
        out = frame.copy()
        out[mask] = 0
        return out

    def masked_fraction(self, mask: np.ndarray, box: tuple[float, float, float, float]) -> float:
        """Share of a normalised box (x1, y1, x2, y2) that lies in the mask."""
        h, w = mask.shape
        x1, y1 = int(max(0, box[0]) * w), int(max(0, box[1]) * h)
        x2, y2 = int(math.ceil(min(1, box[2]) * w)), int(math.ceil(min(1, box[3]) * h))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        return float(mask[y1:y2, x1:x2].mean())

    def should_drop(self, mask: np.ndarray, box: tuple[float, float, float, float]) -> bool:
        return self.masked_fraction(mask, box) >= self.drop_overlap
