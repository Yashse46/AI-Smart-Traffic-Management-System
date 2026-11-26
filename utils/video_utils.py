"""Video I/O, geometry and drawing helpers."""
import os
from pathlib import Path

import cv2
import numpy as np

import config

LEVEL_COLORS = {"LOW": (0, 200, 0), "MEDIUM": (0, 200, 255), "HIGH": (0, 0, 255)}


def open_capture(source):
    """source: file path, RTSP/HTTP URL, or webcam index (int or digit string)."""
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    if isinstance(source, int) and os.name == "nt":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)      # faster webcam start on Windows
    else:
        cap = cv2.VideoCapture(str(source) if isinstance(source, Path) else source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")
    return cap


def video_info(cap):
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return w, h, float(fps), (total if total > 0 else None)


def create_writer(path, fps, size):
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def save_uploaded_file(uploaded_file, dest_dir=None):
    """Persist a Streamlit UploadedFile to uploads/ and return its path."""
    dest_dir = Path(dest_dir or config.UPLOAD_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / Path(uploaded_file.name).name
    data = uploaded_file.getbuffer()
    if not path.exists() or path.stat().st_size != len(data):
        path.write_bytes(data)
    return path


def bgr_to_rgb(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def build_geometry(direction, line_pos, roi_top, w, h):
    """Counting line is perpendicular to the legal flow direction."""
    dx, dy = direction
    if abs(dy) >= abs(dx):
        y = int(line_pos * h)
        line = ((0, y), (w, y))
    else:
        x = int(line_pos * w)
        line = ((x, 0), (x, h))
    top, bottom = int(roi_top * h), int(0.98 * h)
    roi = np.array([(0, top), (w, top), (w, bottom), (0, bottom)], dtype=np.int32)
    return line, roi


def draw_overlay(frame, detections, flagged, line_px, roi_px, stats):
    level = stats["level"]
    col = LEVEL_COLORS[level]
    tint = frame.copy()
    cv2.fillPoly(tint, [roi_px], col)
    frame = cv2.addWeighted(tint, 0.12, frame, 0.88, 0)
    cv2.polylines(frame, [roi_px], True, col, 2)
    cv2.line(frame, line_px[0], line_px[1], (0, 255, 255), 3)

    for d in detections:
        bad = d.track_id in flagged
        c = (0, 0, 255) if bad else config.CLASS_COLORS[d.label]
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 3 if bad else 2)
        tag = f"{'WRONG WAY ' if bad else ''}{d.label}" + (f" #{d.track_id}" if d.track_id >= 0 else "")
        cv2.putText(frame, tag, (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)

    white = (255, 255, 255)
    lines = [("SMART TRAFFIC MONITOR", white)]
    lines += [(f"{n}: {v}", config.CLASS_COLORS[n]) for n, v in stats["counts"].items()]
    lines += [(f"In zone: {stats['in_zone']}", white),
              (f"Traffic: {level}", col),
              (f"Wrong-way: {stats['wrong_way_total']}", (0, 0, 255) if stats["wrong_way_total"] else white)]
    cv2.rectangle(frame, (8, 8), (270, 20 + 24 * len(lines)), (20, 20, 20), -1)
    for i, (text, c) in enumerate(lines):
        cv2.putText(frame, text, (18, 32 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 if i == 0 else 0.55, c, 2 if i == 0 else 1)
    return frame
