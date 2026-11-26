"""Phase 5 - wrong-way detection from trajectory direction."""
from collections import defaultdict

import numpy as np


class WrongWayDetector:
    """
    Compares each vehicle's recent movement vector with the configured legal direction
    using cosine similarity. A vehicle is flagged after `frames_required` consecutive
    frames moving against the flow (cos < cos_threshold).
    """

    def __init__(self, expected_direction, history=20, min_displacement_px=25,
                 cos_threshold=-0.5, frames_required=8):
        d = np.asarray(expected_direction, dtype=float)
        self.expected = d / (np.linalg.norm(d) + 1e-9)
        self.history = history
        self.min_disp = min_displacement_px
        self.cos_threshold = cos_threshold
        self.frames_required = frames_required
        self.streak = defaultdict(int)
        self.alerted = set()
        self.events = []

    def update(self, detections, tracks, frame_idx, fps):
        flagged, new_events = set(), []
        for d in detections:
            tid = d.track_id
            if tid < 0:
                continue
            vec, npts = tracks.displacement(tid, self.history)
            if vec is None or npts < max(self.history // 2, 3):
                continue
            norm = float(np.linalg.norm(vec))
            if norm >= self.min_disp:
                cos = float(np.dot(vec / norm, self.expected))
                if cos < self.cos_threshold:
                    self.streak[tid] += 1
                else:
                    self.streak[tid] = max(0, self.streak[tid] - 2)
            if self.streak[tid] >= self.frames_required:
                flagged.add(tid)
                if tid not in self.alerted:
                    self.alerted.add(tid)
                    ev = {"track_id": int(tid), "label": d.label,
                          "time_sec": round(frame_idx / fps, 2)}
                    self.events.append(ev)
                    new_events.append(ev)
        for tid in [t for t in self.streak if t not in tracks.history]:
            del self.streak[tid]
        return flagged, new_events
