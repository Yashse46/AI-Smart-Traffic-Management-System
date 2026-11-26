"""Phase 3 - counts vehicles crossing a virtual line (each track ID counted once)."""


class LineCounter:
    def __init__(self, p1, p2, classes):
        self.p1 = tuple(map(float, p1))
        self.p2 = tuple(map(float, p2))
        self.counts = {c: 0 for c in classes}
        self.counted = set()
        self.last_side = {}

    @property
    def total(self):
        return sum(self.counts.values())

    def _side(self, p):
        (ax, ay), (bx, by) = self.p1, self.p2
        v = (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)
        return 1 if v >= 0 else -1

    def _on_segment(self, p):
        (ax, ay), (bx, by) = self.p1, self.p2
        dx, dy = bx - ax, by - ay
        t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)
        return -0.05 <= t <= 1.05

    def update(self, detections):
        """Returns list of crossing events: [{'track_id', 'label'}]."""
        events = []
        for d in detections:
            if d.track_id < 0:
                continue
            side = self._side(d.centroid)
            prev = self.last_side.get(d.track_id)
            if (prev is not None and prev != side and d.track_id not in self.counted
                    and self._on_segment(d.centroid)):
                self.counted.add(d.track_id)
                self.counts[d.label] += 1
                events.append({"track_id": d.track_id, "label": d.label})
            self.last_side[d.track_id] = side
        return events

    def prune(self, alive_ids):
        for tid in [t for t in self.last_side if t not in alive_ids]:
            del self.last_side[tid]
