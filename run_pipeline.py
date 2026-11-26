"""
Headless full pipeline (no dashboard): detect, track, count, congestion, wrong-way, DB logging.

    python run_pipeline.py --source traffic.mp4 --save-video
    python run_pipeline.py --source 0              # webcam
"""
import argparse
import json

import config
from database.connection import TrafficDB
from modules.detector import VehicleDetector
from modules.pipeline import Settings, TrafficSession


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="traffic.mp4")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--frame-skip", type=int, default=1)
    ap.add_argument("--direction", default="0,1", help="legal flow as dx,dy  (0,1 = top->bottom)")
    args = ap.parse_args()

    dx, dy = (float(v) for v in args.direction.split(","))
    db = TrafficDB()
    print(f"Database backend: {db.backend}" + (f"  (MySQL unavailable: {db.error})" if db.error else ""))
    session = TrafficSession(VehicleDetector(), args.source, Settings(expected_direction=(dx, dy)),
                             db=db, save_video=args.save_video, frame_skip=args.frame_skip)
    for res in session.run():
        if res.frame_idx % 30 == 0:
            s = res.stats
            print(f"t={s['time_sec']:6.1f}s  total={s['total']:4d}  zone={s['in_zone']:3d}  "
                  f"traffic={s['level']:<6}  wrong-way={s['wrong_way_total']}  {s['proc_fps']:.1f} FPS")
    print(json.dumps(session.summary(), indent=2))


if __name__ == "__main__":
    main()
