"""
End-to-end logic test WITHOUT YOLO or a GPU.
A scripted detector replays known vehicle trajectories on a synthetic video, so we can
verify counting, congestion, wrong-way detection, DB logging and analytics.

    python tests/test_pipeline.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from database.connection import TrafficDB
from modules.detector import Detection
from modules.pipeline import Settings, TrafficSession
from utils import analytics as an

W, H, FPS, N = 640, 480, 10, 110


class ScriptedDetector:
    """Replays a fixed scene: 2 legal cars/trucks, 1 wrong-way bike, 10 slow queued cars."""

    def __init__(self):
        self.f = 0

    def reset_tracking(self):
        self.f = 0

    @staticmethod
    def _box(x, y):
        return (x - 20, y - 30, x + 20, y)

    def track(self, frame):
        t = self.f / (N - 1)
        self.f += 1
        dets = [
            Detection(1, 2, "Car", 0.9, self._box(100, 120 + 320 * t)),     # down  (legal)
            Detection(2, 7, "Truck", 0.9, self._box(250, 140 + 310 * t)),   # down  (legal)
            Detection(3, 3, "Bike", 0.9, self._box(400, 450 - 300 * t)),    # UP    (wrong way)
        ]
        for k in range(10):                                                 # slow queue in zone
            dets.append(Detection(10 + k, 2, "Car", 0.8, self._box(30 + 55 * k, 200 + 0.02 * self.f * 10)))
        return dets


def make_video(path):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for _ in range(N):
        wr.write(np.full((H, W, 3), 60, dtype=np.uint8))
    wr.release()


def main():
    tmp = Path(tempfile.mkdtemp())
    video = tmp / "synthetic.avi"
    make_video(video)
    db = TrafficDB(backend="sqlite", sqlite_path=tmp / "test.db")

    settings = Settings(high_count=12, medium_count=8)      # 13 vehicles in zone, all slow -> HIGH
    session = TrafficSession(ScriptedDetector(), str(video), settings, db=db, source_name="synthetic")
    last = None
    for last in session.run():
        pass
    summ = session.summary()
    print(summ)

    assert summ["counts"]["Car"] == 1 and summ["counts"]["Truck"] == 1 and summ["counts"]["Bike"] == 1, summ["counts"]
    assert summ["total_vehicles"] == 3
    assert [e["track_id"] for e in summ["wrong_way_events"]] == [3], summ["wrong_way_events"]
    assert last.stats["level"] == "HIGH", last.stats
    print("OK  counting, wrong-way and congestion logic")

    events, log, wrong = db.get_events(), db.get_traffic_log(), db.get_wrong_way()
    assert len(events) == 3 and len(wrong) == 1 and len(log) >= 10
    assert db.list_sessions().iloc[0]["total_vehicles"] == 3
    print("OK  database logging")

    for g in ("Minute", "Hour", "Day"):
        table = an.counts_by_period(events, g)
        assert table["Total"].sum() == 3
    summary = an.build_summary(events, log, wrong)
    figs = [an.fig_counts_by_period(table, "Day"), an.fig_density_timeline(log),
            an.fig_congestion_share(log), an.fig_vehicle_mix(events), an.fig_speed(log)]
    html = an.build_html_report("Test", summary, figs, {"Counts": table})
    assert "<table" in html and "Total vehicles" in html
    print("OK  analytics, charts and HTML report")
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
