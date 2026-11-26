"""Phase 4 - traffic density and LOW / MEDIUM / HIGH congestion classification."""
from collections import deque

import cv2
import numpy as np

LOW, MEDIUM, HIGH = "LOW", "MEDIUM", "HIGH"


class CongestionAnalyzer:
    """
    LOW    : few vehicles in the monitored zone
    MEDIUM : many vehicles in the zone (or a moderate number moving slowly)
    HIGH   : very many vehicles in the zone AND they are moving slowly
    Counts and speeds are smoothed over a short window to avoid flicker.
    """

    def __init__(self, roi_px, fps, frame_height, medium_count=8, high_count=15,
                 slow_speed=0.06, smoothing_seconds=2):
        self.roi = np.asarray(roi_px, dtype=np.int32)
        self.roi_area = float(cv2.contourArea(self.roi))
        self.fps, self.h = fps, frame_height
        self.medium_count, self.high_count, self.slow_speed = medium_count, high_count, slow_speed
        n = max(int(smoothing_seconds * fps), 1)
        self.count_buf = deque(maxlen=n)
        self.speed_buf = deque(maxlen=n)

    def _in_zone(self, pt):
        return cv2.pointPolygonTest(self.roi, (float(pt[0]), float(pt[1])), False) >= 0

    def update(self, detections, tracks):
        zone = [d for d in detections if self._in_zone(d.centroid)]
        n = len(zone)
        area = sum(max(0.0, d.box[2] - d.box[0]) * max(0.0, d.box[3] - d.box[1]) for d in zone)
        density = min(100.0, 100.0 * area / self.roi_area) if self.roi_area > 0 else 0.0

        speeds = [s for d in zone if d.track_id >= 0
                  for s in [tracks.speed(d.track_id, self.fps, self.h)] if s is not None]
        self.count_buf.append(n)
        if speeds:
            self.speed_buf.append(float(np.mean(speeds)))

        avg_n = float(np.mean(self.count_buf))
        avg_speed = float(np.mean(self.speed_buf)) if self.speed_buf else None
        slow = avg_speed is not None and avg_speed < self.slow_speed

        if avg_n >= self.high_count and slow:
            level = HIGH
        elif avg_n >= self.medium_count or (avg_n >= self.medium_count // 2 and slow):
            level = MEDIUM
        else:
            level = LOW
        return {"vehicles_in_zone": n, "avg_speed": avg_speed or 0.0,
                "density_pct": density, "level": level}
