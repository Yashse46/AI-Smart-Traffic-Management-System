"""
Phase 1 - quick YOLO11 vehicle detection on a video file.

    python detect.py --video traffic.mp4
"""
import argparse
from collections import defaultdict

import cv2

import config
from modules.detector import VehicleDetector
from utils.video_utils import create_writer, open_capture, video_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="traffic.mp4")
    ap.add_argument("--output", default=str(config.OUTPUT_DIR / "detected_traffic.mp4"))
    ap.add_argument("--show", action="store_true", help="live preview (press q to quit)")
    args = ap.parse_args()

    cap = open_capture(args.video)
    w, h, fps, _ = video_info(cap)
    writer = create_writer(args.output, fps, (w, h))
    detector = VehicleDetector()
    print(f"Model device: {detector.device}")

    unique = defaultdict(set)                 # class name -> set of track IDs
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for d in detector.track(frame):
            if d.track_id >= 0:
                unique[d.label].add(d.track_id)
            x1, y1, x2, y2 = map(int, d.box)
            col = config.CLASS_COLORS[d.label]
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            cv2.putText(frame, f"{d.label} #{d.track_id} {d.conf:.2f}", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        writer.write(frame)
        if args.show:
            cv2.imshow("YOLO11 vehicle detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print("\n========== TRAFFIC REPORT ==========")
    for name in config.VEHICLE_CLASSES.values():
        print(f"{name}: {len(unique[name])}")
    print("-" * 36)
    print(f"Total Unique Vehicles: {sum(len(v) for v in unique.values())}")
    print(f"Output saved: {args.output}")


if __name__ == "__main__":
    main()
