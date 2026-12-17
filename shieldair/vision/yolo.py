"""Ultralytics YOLOv8 detector + tracker (ground station, RGB or thermal).

Ultralytics is imported on first use so the rest of ShieldAir (and its tests)
runs without torch. Use a stock COCO model (`yolov8n.pt`, ...) or a model
fine-tuned on aerial / thermal security footage; class names must map through
COCO_TO_SECURITY (person, car, truck, bus, motorcycle, bicycle), plus any
`extra_labels` (weapon classes of a custom fixed-camera model). Separate
models per sensor are supported because thermal imagery needs its own weights.
"""

from __future__ import annotations

import numpy as np

from .detection import COCO_TO_SECURITY, Detection


def to_uint8(frame: np.ndarray) -> np.ndarray:
    """8-bit, 3-channel frame for YOLO. 16-bit / float thermal is stretched to its own 1st-99th percentile."""
    if frame.dtype != np.uint8:
        f = frame.astype(np.float32)
        lo, hi = np.percentile(f, (1, 99))
        frame = (np.clip((f - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    if frame.ndim == 2:
        frame = np.repeat(frame[:, :, None], 3, axis=2)
    elif frame.shape[2] == 1:
        frame = np.repeat(frame, 3, axis=2)
    return frame


class YoloDetector:
    def __init__(self, weights: dict[str, str] | str = "yolov8n.pt", *, conf: float = 0.25, iou: float = 0.5,
                 imgsz: int = 960, tracker: str = "bytetrack.yaml", device: str | None = None,
                 extra_labels: set[str] | frozenset[str] = frozenset(), only_extra: bool = False,
                 track_id_offset: int = 0):
        self.weights = {"rgb": weights, "thermal": weights} if isinstance(weights, str) else dict(weights)
        extra = {c.lower() for c in extra_labels}
        self.labels = extra if only_extra else set(COCO_TO_SECURITY) | extra
        self.track_id_offset = track_id_offset
        self.conf, self.iou, self.imgsz, self.tracker, self.device = conf, iou, imgsz, tracker, device
        self._models: dict[str, object] = {}

    def _model(self, sensor: str):
        if sensor not in self._models:
            from ultralytics import YOLO     # optional heavy dependency

            self._models[sensor] = YOLO(self.weights.get(sensor) or self.weights["rgb"])
        return self._models[sensor]

    def detect(self, frame: np.ndarray, sensor: str = "rgb") -> list[Detection]:
        frame = to_uint8(frame)              # 16-bit / single-channel thermal -> 8-bit, 3 channels
        model = self._model(sensor)
        res = model.track(frame, persist=True, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                          tracker=self.tracker, device=self.device, verbose=False)[0]
        names = res.names
        h, w = frame.shape[:2]
        out = []
        boxes = res.boxes
        if boxes is None:
            return out
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        for xyxy, conf, cls, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist(), ids,
                                     strict=True):
            name = str(names[cls]).lower()
            if name not in self.labels:
                continue
            x1, y1, x2, y2 = xyxy
            if tid is not None:
                tid += self.track_id_offset
            out.append(Detection(name, float(conf), x1 / w, y1 / h, x2 / w, y2 / h, track_id=tid, sensor=sensor))
        return out


class CombinedDetector:
    """Runs several detectors on the same frame (e.g. COCO people + a custom weapon model)."""

    def __init__(self, detectors: list):
        self.detectors = list(detectors)

    def detect(self, frame: np.ndarray, sensor: str = "rgb") -> list[Detection]:
        out: list[Detection] = []
        for d in self.detectors:
            out += d.detect(frame, sensor)
        return out
