"""Phase 1 / 2 - YOLO11 vehicle detection and ByteTrack tracking."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config


@dataclass
class Detection:
    track_id: int          # -1 when untracked
    cls_id: int
    label: str
    conf: float
    box: tuple             # (x1, y1, x2, y2)

    @property
    def centroid(self):
        """Bottom-centre of the box = where the vehicle touches the road."""
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2.0, float(y2))


class VehicleDetector:
    def __init__(self, model_path=None, conf=config.CONF_THRESHOLD, iou=config.IOU_THRESHOLD,
                 imgsz=config.IMG_SIZE, device=None):
        from ultralytics import YOLO      # lazy import keeps other modules testable
        import torch

        path = Path(model_path) if model_path else config.MODEL_PATH
        try:
            self.model = YOLO(str(path))              # downloads into models/ if missing
        except Exception:
            self.model = YOLO(path.name)              # fall back to current directory
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.conf, self.iou, self.imgsz = conf, iou, imgsz

    @property
    def class_ids(self):
        return list(config.VEHICLE_CLASSES)

    def _parse(self, result):
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.int().cpu().tolist()
        conf = boxes.conf.cpu().tolist()
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [-1] * len(cls)
        return [Detection(int(i), int(c), config.VEHICLE_CLASSES[c], float(p), tuple(map(float, b)))
                for i, c, p, b in zip(ids, cls, conf, xyxy) if c in config.VEHICLE_CLASSES]

    def detect(self, frame):
        """Plain detection (no IDs)."""
        res = self.model.predict(frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                 classes=self.class_ids, device=self.device,
                                 verbose=False)[0]
        return self._parse(res)

    def track(self, frame):
        """Detection + persistent track IDs (ByteTrack)."""
        res = self.model.track(frame, persist=True, tracker=config.TRACKER_CONFIG,
                               conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                               classes=self.class_ids, device=self.device,
                               verbose=False)[0]
        return self._parse(res)

    def reset_tracking(self):
        """Call before a new video so IDs restart cleanly."""
        if getattr(self.model, "predictor", None) is not None:
            self.model.predictor = None