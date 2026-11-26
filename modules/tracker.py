"""Phase 2 - keeps a short trajectory for every tracked vehicle."""
from collections import deque

import numpy as np


class TrackManager:
    def __init__(self, history_len=30, max_age_frames=90):
        self.history_len = history_len
        self.max_age = max_age_frames
        self.history = {}      # track_id -> deque[(x, y, frame_idx)]
        self.last_seen = {}
        self.labels = {}

    def update(self, detections, frame_idx):
        for d in detections:
            if d.track_id < 0:
                continue
            h = self.history.setdefault(d.track_id, deque(maxlen=self.history_len))
            x, y = d.centroid
            h.append((x, y, frame_idx))
            self.last_seen[d.track_id] = frame_idx
            self.labels[d.track_id] = d.label
        for tid in [t for t, f in self.last_seen.items() if frame_idx - f > self.max_age]:
            self.history.pop(tid, None)
            self.last_seen.pop(tid, None)
            self.labels.pop(tid, None)

    def displacement(self, tid, n):
        """Movement vector over the last n points -> (vector, points_used)."""
        h = self.history.get(tid)
        if not h or len(h) < 2:
            return None, 0
        pts = list(h)[-n:]
        vec = np.array(pts[-1][:2]) - np.array(pts[0][:2])
        return vec, len(pts)

    def speed(self, tid, fps, frame_height, window=10, min_points=5):
        """Speed in frame-heights per second (camera-independent unit)."""
        h = self.history.get(tid)
        if not h or len(h) < min_points:
            return None
        pts = list(h)[-window:]
        dt = (pts[-1][2] - pts[0][2]) / fps
        if dt <= 0:
            return None
        dist = float(np.linalg.norm(np.array(pts[-1][:2]) - np.array(pts[0][:2])))
        return dist / dt / frame_height
