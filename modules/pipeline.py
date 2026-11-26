"""Ties detection, tracking, counting, congestion and wrong-way detection together."""
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2

import config
from modules.congestion import CongestionAnalyzer
from modules.tracker import TrackManager
from modules.vehicle_counter import LineCounter
from modules.wrong_way import WrongWayDetector
from utils.video_utils import (build_geometry, create_writer, draw_overlay, open_capture,
                               video_info)


@dataclass
class Settings:
    expected_direction: tuple = config.EXPECTED_DIRECTION
    line_position: float = config.COUNT_LINE_POSITION
    roi_top: float = config.ROI_TOP
    medium_count: int = config.CONGESTION["medium_count"]
    high_count: int = config.CONGESTION["high_count"]
    slow_speed: float = config.CONGESTION["slow_speed"]
    smoothing_seconds: float = config.CONGESTION["smoothing_seconds"]
    wrong_history: int = config.WRONG_WAY["history"]
    min_displacement_px: float = config.WRONG_WAY["min_displacement_px"]
    cos_threshold: float = config.WRONG_WAY["cos_threshold"]
    frames_required: int = config.WRONG_WAY["frames_required"]


@dataclass
class FrameResult:
    frame: object
    detections: list
    flagged: set
    crossings: list
    new_wrong_way: list
    stats: dict
    frame_idx: int
    time_sec: float


class TrafficPipeline:
    """Frame-by-frame analysis: detect -> track -> count -> congestion -> wrong-way."""

    def __init__(self, detector, width, height, fps, settings=None):
        s = settings or Settings()
        self.detector, self.w, self.h, self.fps = detector, width, height, fps
        self.line_px, self.roi_px = build_geometry(s.expected_direction, s.line_position,
                                                   s.roi_top, width, height)
        self.tracks = TrackManager(history_len=max(30, s.wrong_history + 5))
        self.counter = LineCounter(*self.line_px, classes=list(config.VEHICLE_CLASSES.values()))
        self.congestion = CongestionAnalyzer(self.roi_px, fps, height, s.medium_count, s.high_count,
                                             s.slow_speed, s.smoothing_seconds)
        self.wrong_way = WrongWayDetector(s.expected_direction, s.wrong_history,
                                          s.min_displacement_px, s.cos_threshold, s.frames_required)
        self.frame_idx = 0
        self._proc_fps = 0.0

    def process(self, frame):
        t0 = time.perf_counter()
        dets = self.detector.track(frame)
        self.frame_idx += 1
        self.tracks.update(dets, self.frame_idx)
        crossings = self.counter.update(dets)
        self.counter.prune(set(self.tracks.history))
        zone = self.congestion.update(dets, self.tracks)
        flagged, new_ww = self.wrong_way.update(dets, self.tracks, self.frame_idx, self.fps)

        inst = 1.0 / max(time.perf_counter() - t0, 1e-6)
        self._proc_fps = inst if self._proc_fps == 0 else 0.9 * self._proc_fps + 0.1 * inst
        stats = {
            "time_sec": self.frame_idx / self.fps,
            "counts": dict(self.counter.counts),
            "total": self.counter.total,
            "in_zone": zone["vehicles_in_zone"],
            "avg_speed": zone["avg_speed"],
            "density_pct": zone["density_pct"],
            "level": zone["level"],
            "wrong_way_total": len(self.wrong_way.alerted),
            "proc_fps": self._proc_fps,
        }
        out = draw_overlay(frame, dets, flagged, self.line_px, self.roi_px, stats)
        return FrameResult(out, dets, flagged, crossings, new_ww, stats,
                           self.frame_idx, stats["time_sec"])


class TrafficSession:
    """
    Runs a complete session over one video source:
    reads frames, runs the pipeline, writes records to the database, saves wrong-way
    snapshots and (optionally) an annotated video.  Use `for res in session.run(): ...`
    """

    def __init__(self, detector, source, settings=None, db=None, source_name=None,
                 is_live=None, start_dt=None, save_video=False, frame_skip=1,
                 max_width=config.MAX_FRAME_WIDTH):
        self.detector, self.source, self.settings, self.db = detector, source, settings, db
        self.source_name = source_name or str(source)
        if is_live is None:
            is_live = isinstance(source, int) or (isinstance(source, str) and
                                                  (source.isdigit() or "://" in source))
        self.is_live = is_live
        self.start_dt = start_dt or datetime.now()
        self.save_video, self.frame_skip, self.max_width = save_video, max(1, frame_skip), max_width
        self.cap = self.writer = self.pipeline = None
        self.session_id = None
        self.total_frames = None
        self.read_idx = 0
        self.output_video = None
        self.db_error = None
        self._closed = False
        self._last_log = -1e9

    @property
    def progress(self):
        if self.total_frames:
            return min(1.0, self.read_idx / self.total_frames)
        return None

    def run(self):
        self.cap = open_capture(self.source)
        w, h, src_fps, self.total_frames = video_info(self.cap)
        scale = min(1.0, self.max_width / w)
        size = (int(w * scale), int(h * scale))
        eff_fps = src_fps / self.frame_skip
        self.detector.reset_tracking()
        self.pipeline = TrafficPipeline(self.detector, size[0], size[1], eff_fps, self.settings)
        if self.save_video:
            self.output_video = config.OUTPUT_DIR / f"annotated_{datetime.now():%Y%m%d_%H%M%S}.mp4"
            self.writer = create_writer(self.output_video, eff_fps, size)
        if self.db:
            self.session_id = self.db.start_session(self.source_name, self.start_dt)
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                self.read_idx += 1
                if (self.read_idx - 1) % self.frame_skip:
                    continue
                if scale < 1.0:
                    frame = cv2.resize(frame, size)
                res = self.pipeline.process(frame)
                ts = datetime.now() if self.is_live else self.start_dt + timedelta(seconds=res.time_sec)
                self._persist(res, ts)
                if self.writer is not None:
                    self.writer.write(res.frame)
                yield res
        finally:
            self.close()

    def _persist(self, res, ts):
        for ev in res.new_wrong_way:                       # snapshots work even without a DB
            path = config.SNAPSHOT_DIR / f"s{self.session_id or 0}_id{ev['track_id']}_{ev['label']}.jpg"
            cv2.imwrite(str(path), res.frame)
            ev["snapshot"] = str(path)
        if not self.db or self.session_id is None:
            return
        try:
            for ev in res.crossings:
                self.db.log_vehicle(self.session_id, ts, ev["track_id"], ev["label"])
            if res.time_sec - self._last_log >= config.LOG_INTERVAL_SECONDS:
                s = res.stats
                self.db.log_traffic(self.session_id, ts, s["in_zone"], s["avg_speed"],
                                    s["density_pct"], s["level"])
                self._last_log = res.time_sec
            for ev in res.new_wrong_way:
                self.db.log_wrong_way(self.session_id, ts, ev["track_id"], ev["label"], ev["snapshot"])
        except Exception as e:                              # never crash the video loop on DB issues
            self.db_error = str(e)

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.cap is not None:
            self.cap.release()
        if self.writer is not None:
            self.writer.release()
        if self.db and self.session_id is not None and self.pipeline is not None:
            try:
                self.db.end_session(self.session_id, self.pipeline.counter.total)
            except Exception as e:
                self.db_error = str(e)

    def summary(self):
        p = self.pipeline
        return {
            "session_id": self.session_id,
            "source": self.source_name,
            "duration_sec": round(p.frame_idx / p.fps, 1) if p else 0,
            "total_vehicles": p.counter.total if p else 0,
            "counts": dict(p.counter.counts) if p else {},
            "wrong_way_events": list(p.wrong_way.events) if p else [],
            "annotated_video": str(self.output_video) if self.output_video else None,
        }
