"""MySQL storage (with automatic SQLite fallback so the app always runs)."""
import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import pandas as pd

import config

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, started_at TEXT NOT NULL,
    ended_at TEXT, total_vehicles INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS vehicle_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL, logged_at TEXT NOT NULL,
    track_id INTEGER, vehicle_type TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS traffic_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL, logged_at TEXT NOT NULL,
    vehicles_in_zone INTEGER, avg_speed REAL, density_pct REAL, congestion_level TEXT);
CREATE TABLE IF NOT EXISTS wrong_way_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL, logged_at TEXT NOT NULL,
    track_id INTEGER, vehicle_type TEXT, snapshot_path TEXT);
CREATE INDEX IF NOT EXISTS idx_ve_time ON vehicle_events(logged_at);
CREATE INDEX IF NOT EXISTS idx_tl_time ON traffic_log(logged_at);
"""


def _fmt(ts):
    if isinstance(ts, datetime):
        return ts.strftime("%Y-%m-%d %H:%M:%S")
    return str(ts)


class TrafficDB:
    def __init__(self, backend=None, sqlite_path=None):
        self.backend = None
        self.error = None            # reason MySQL was not used (if any)
        self.conn = None
        self._lock = threading.RLock()
        self._sqlite_path = sqlite_path or config.SQLITE_PATH
        self._connect(backend or config.DB_BACKEND)
        self._init_schema()

    # ------------------------------------------------------------ connection
    def _connect(self, backend):
        if backend in ("auto", "mysql"):
            try:
                import mysql.connector
                cfg = dict(config.MYSQL)
                boot = mysql.connector.connect(host=cfg["host"], port=cfg["port"], user=cfg["user"],
                                               password=cfg["password"], connection_timeout=3)
                cur = boot.cursor()
                cur.execute(f"CREATE DATABASE IF NOT EXISTS `{cfg['database']}`")
                boot.commit()
                cur.close()
                boot.close()
                self.conn = mysql.connector.connect(connection_timeout=10, **cfg)
                self.backend = "mysql"
                return
            except Exception as e:
                self.error = str(e)
                if backend == "mysql":
                    raise
        self.conn = sqlite3.connect(str(self._sqlite_path), check_same_thread=False)
        self.backend = "sqlite"

    def _init_schema(self):
        with self._lock:
            if self.backend == "sqlite":
                self.conn.executescript(SQLITE_SCHEMA)
                self.conn.commit()
                return
            text = (Path(__file__).with_name("schema.sql")).read_text()
            text = "\n".join(l for l in text.splitlines() if not l.strip().startswith("--"))
            cur = self.conn.cursor()
            for stmt in filter(None, (s.strip() for s in text.split(";"))):
                if re.match(r"(?i)^(create database|use)\b", stmt):
                    continue
                cur.execute(stmt)
            self.conn.commit()
            cur.close()

    # ------------------------------------------------------------ helpers
    def _run(self, sql, params=(), fetch=False):
        with self._lock:
            if self.backend == "mysql":
                self.conn.ping(reconnect=True, attempts=3, delay=1)
                sql = sql.replace("?", "%s")
            cur = self.conn.cursor()
            try:
                cur.execute(sql, params)
                if fetch:
                    cols = [c[0] for c in cur.description]
                    return cur.fetchall(), cols
                self.conn.commit()
                return cur.lastrowid
            finally:
                cur.close()

    def _df(self, sql, params=(), time_cols=("logged_at",)):
        rows, cols = self._run(sql, params, fetch=True)
        df = pd.DataFrame(rows, columns=cols)
        for c in time_cols:
            if c in df.columns:
                df[c] = pd.to_datetime(df[c])
        return df

    # ------------------------------------------------------------ writes
    def start_session(self, source, started_at):
        return int(self._run("INSERT INTO sessions (source, started_at) VALUES (?, ?)",
                             (str(source), _fmt(started_at))))

    def end_session(self, session_id, total_vehicles):
        self._run("UPDATE sessions SET ended_at = ?, total_vehicles = ? WHERE id = ?",
                  (_fmt(datetime.now()), int(total_vehicles), int(session_id)))

    def log_vehicle(self, session_id, ts, track_id, vehicle_type):
        self._run("INSERT INTO vehicle_events (session_id, logged_at, track_id, vehicle_type) "
                  "VALUES (?, ?, ?, ?)", (int(session_id), _fmt(ts), int(track_id), vehicle_type))

    def log_traffic(self, session_id, ts, in_zone, avg_speed, density_pct, level):
        self._run("INSERT INTO traffic_log (session_id, logged_at, vehicles_in_zone, avg_speed, "
                  "density_pct, congestion_level) VALUES (?, ?, ?, ?, ?, ?)",
                  (int(session_id), _fmt(ts), int(in_zone), float(avg_speed),
                   float(density_pct), level))

    def log_wrong_way(self, session_id, ts, track_id, vehicle_type, snapshot_path):
        self._run("INSERT INTO wrong_way_events (session_id, logged_at, track_id, vehicle_type, "
                  "snapshot_path) VALUES (?, ?, ?, ?, ?)",
                  (int(session_id), _fmt(ts), int(track_id), vehicle_type, snapshot_path))

    def delete_session(self, session_id):
        for t in ("vehicle_events", "traffic_log", "wrong_way_events"):
            self._run(f"DELETE FROM {t} WHERE session_id = ?", (int(session_id),))
        self._run("DELETE FROM sessions WHERE id = ?", (int(session_id),))

    # ------------------------------------------------------------ reads
    def list_sessions(self):
        return self._df("SELECT id, source, started_at, ended_at, total_vehicles FROM sessions "
                        "ORDER BY id DESC", time_cols=("started_at", "ended_at"))

    def _by_session(self, table, order, session_id):
        if session_id is None:
            return self._df(f"SELECT * FROM {table} ORDER BY {order}")
        return self._df(f"SELECT * FROM {table} WHERE session_id = ? ORDER BY {order}",
                        (int(session_id),))

    def get_events(self, session_id=None):
        return self._by_session("vehicle_events", "logged_at", session_id)

    def get_traffic_log(self, session_id=None):
        return self._by_session("traffic_log", "logged_at", session_id)

    def get_wrong_way(self, session_id=None):
        return self._by_session("wrong_way_events", "logged_at", session_id)
