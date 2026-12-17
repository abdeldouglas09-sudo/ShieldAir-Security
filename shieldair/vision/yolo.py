"""Ultralytics YOLOv8 detector + tracker (ground station, RGB or thermal).

Ultralytics is imported on first use so the rest of ShieldAir (and its tests)
runs without torch. Use a stock COCO model (`yolov8n.pt`, ...) or a model
fine-tuned on aerial / thermal security footage; class names must map through
COCO_TO_SECURITY (person, car, truck, bus, motorcycle, bicycle). Separate
models per sensor are supported because thermal imagery needs its own weights.
"""

from __future__ import annotations

import numpy as np

from .detection import COCO_TO_SECURITY, Detection


class YoloDetector:
    def __init__(self, weights: dict[str, str] | str = "yolov8n.pt", *, conf: float = 0.25, iou: float = 0.5,
                 imgsz: int = 960, tracker: str = "bytetrack.yaml", device: str | None = None):
        self.weights = {"rgb": weights, "thermal": weights} if isinstance(weights, str) else dict(weights)
        self.conf, self.iou, self.imgsz, self.tracker, self.device = conf, iou, imgsz, tracker, device
        self._models: dict[str, object] = {}

    def _model(self, sensor: str):
        if sensor not in self._models:
            from ultralytics import YOLO     # optional heavy dependency

            self._models[sensor] = YOLO(self.weights.get(sensor) or self.weights["rgb"])
        return self._models[sensor]

    def detect(self, frame: np.ndarray, sensor: str = "rgb") -> list[Detection]:
        if frame.ndim == 2:                  # single-channel thermal -> 3 channels for YOLO
            frame = np.repeat(frame[:, :, None], 3, axis=2)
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
            if name not in COCO_TO_SECURITY:
                continue
            x1, y1, x2, y2 = xyxy
            out.append(Detection(name, float(conf), x1 / w, y1 / h, x2 / w, y2 / h, track_id=tid, sensor=sensor))
        return out
