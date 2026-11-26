"""
AI-Based Smart Traffic Management and Vehicle Analytics System  -  Streamlit dashboard.

    streamlit run app.py
"""
import sys
from datetime import datetime, time as dtime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import streamlit as st

import config
from database.connection import TrafficDB
from modules.pipeline import Settings, TrafficSession
from utils import analytics as an
from utils.video_utils import bgr_to_rgb, save_uploaded_file

st.set_page_config(page_title="Smart Traffic Management", page_icon="🚦", layout="wide")

DIRECTIONS = {
    "Top → Bottom (toward camera)": (0, 1),
    "Bottom → Top (away from camera)": (0, -1),
    "Left → Right": (1, 0),
    "Right → Left": (-1, 0),
}
LEVEL_BADGE = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}


# --------------------------------------------------------------- helpers
def _st_version():
    try:
        return tuple(int(x) for x in st.__version__.split(".")[:2])
    except Exception:
        return (0, 0)


_FULL_WIDTH = {"width": "stretch"} if _st_version() >= (1, 50) else {"use_container_width": True}


def _stretch(fn, *args, **kwargs):
    """Full-width rendering that works across Streamlit versions."""
    try:
        return fn(*args, **kwargs, **_FULL_WIDTH)
    except TypeError:
        return fn(*args, **kwargs)


@st.cache_resource(show_spinner=False)
def get_db():
    return TrafficDB()


@st.cache_resource(show_spinner=False)
def get_detector():
    from modules.detector import VehicleDetector       # heavy import only when needed
    return VehicleDetector()


# --------------------------------------------------------------- live page
def live_page(db):
    st.title("🚦 Live Traffic Monitoring")
    st.caption("YOLO11 detection • ByteTrack tracking • line counting • congestion • wrong-way alerts")

    with st.sidebar:
        st.header("1 · Video source")
        src_type = st.radio("Source", ["Upload video", "Video in uploads/ folder", "Webcam", "RTSP / IP camera"])
        source, source_name, is_live = None, None, False
        if src_type == "Upload video":
            up = st.file_uploader("MP4 / AVI / MOV / MKV", type=["mp4", "avi", "mov", "mkv"])
            if up:
                source, source_name = str(save_uploaded_file(up)), up.name
        elif src_type == "Video in uploads/ folder":
            files = sorted(p.name for p in config.UPLOAD_DIR.iterdir()
                           if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"))
            if files:
                pick = st.selectbox("File", files)
                source, source_name = str(config.UPLOAD_DIR / pick), pick
            else:
                st.info("Put videos in the uploads/ folder.")
        elif src_type == "Webcam":
            idx = st.number_input("Camera index", 0, 10, 0)
            source, source_name, is_live = int(idx), f"Webcam {int(idx)}", True
        else:
            url = st.text_input("Stream URL", placeholder="rtsp://user:pass@192.168.1.10:554/stream")
            if url:
                source, source_name, is_live = url, url, True

        st.header("2 · Detection")
        conf = st.slider("Confidence threshold", 0.10, 0.90, config.CONF_THRESHOLD, 0.05)
        frame_skip = st.slider("Process every Nth frame", 1, 5, 1,
                               help="Higher = faster on a laptop GPU, slightly less accurate.")
        save_video = st.checkbox("Save annotated video to outputs/", value=False)

        st.header("3 · Traffic rules")
        direction_name = st.selectbox("Legal traffic direction (as seen in the video)", list(DIRECTIONS))
        line_pos = st.slider("Counting line position", 0.20, 0.90, config.COUNT_LINE_POSITION, 0.01)
        roi_top = st.slider("Monitoring zone starts at", 0.0, 0.70, config.ROI_TOP, 0.01)
        with st.expander("Congestion & wrong-way tuning"):
            medium = st.number_input("MEDIUM when vehicles in zone ≥", 1, 100, config.CONGESTION["medium_count"])
            high = st.number_input("HIGH when vehicles in zone ≥ (and slow)", 2, 200, config.CONGESTION["high_count"])
            slow = st.number_input("'Slow' speed below (frame-heights/s)", 0.005, 1.0,
                                   float(config.CONGESTION["slow_speed"]), 0.005, format="%.3f")
            frames_req = st.number_input("Wrong-way: frames before alert", 2, 60, config.WRONG_WAY["frames_required"])
        with st.expander("Video start time (for uploaded videos)"):
            d = st.date_input("Date", datetime.now().date())
            t = st.time_input("Time", dtime(datetime.now().hour, 0))
            start_dt = datetime.combine(d, t)

    b1, b2, _ = st.columns([1, 1, 4])
    start = b1.button("▶ Start analysis", type="primary", disabled=source is None)
    b2.button("⏹ Stop")                                  # any rerun interrupts a running loop

    left, right = st.columns([3, 1.3])
    video_ph = left.empty()
    chart_ph = left.empty()
    with right:
        status_ph = st.empty()
        counts_ph = st.empty()
        alert_ph = st.empty()
        info_ph = st.empty()

    if not start:
        video_ph.info("Choose a source in the sidebar and press **Start analysis**. "
                      "Press **Stop** at any time.")
        return

    with st.spinner("Loading YOLO11n model (first run downloads ~6 MB)..."):
        detector = get_detector()
    detector.conf = conf

    settings = Settings(
        expected_direction=DIRECTIONS[direction_name], line_position=line_pos, roi_top=roi_top,
        medium_count=int(medium), high_count=int(high), slow_speed=float(slow),
        frames_required=int(frames_req))
    session = TrafficSession(detector, source, settings, db=db, source_name=source_name,
                             is_live=is_live, start_dt=start_dt, save_video=save_video,
                             frame_skip=frame_skip)
    progress = st.progress(0.0) if not is_live else None
    history, shown = [], 0
    try:
        for res in session.run():
            if res.frame_idx % 2:                               # refresh UI every 2nd processed frame
                continue
            s = res.stats
            _stretch(video_ph.image, bgr_to_rgb(res.frame))
            status_ph.markdown(f"### Traffic: :{LEVEL_BADGE[s['level']]}[{s['level']}]")
            with counts_ph.container():
                st.metric("Total vehicles", s["total"])
                a, b = st.columns(2)
                a.metric("Cars", s["counts"]["Car"]); b.metric("Bikes", s["counts"]["Bike"])
                a.metric("Buses", s["counts"]["Bus"]); b.metric("Trucks", s["counts"]["Truck"])
            if s["wrong_way_total"]:
                alert_ph.error(f"🚨 Wrong-way vehicles detected: {s['wrong_way_total']}")
            else:
                alert_ph.success("No wrong-way driving")
            info_ph.caption(f"In zone: {s['in_zone']} · Zone occupancy: {s['density_pct']:.0f}% · "
                            f"{s['proc_fps']:.1f} FPS · {session.pipeline.fps and s['time_sec']:.1f}s of video")
            history.append(s["in_zone"])
            if len(history) % 10 == 0:
                chart_ph.line_chart(pd.DataFrame({"Vehicles in zone": history[-300:]}), height=200)
            if progress is not None and session.progress is not None:
                progress.progress(session.progress)
    except RuntimeError as e:
        st.error(str(e))
        return
    finally:
        session.close()

    if progress is not None:
        progress.progress(1.0)
    st.success("Analysis finished. Open **Analytics & Reports** in the sidebar for full reports.")
    summ = session.summary()
    with st.expander("Session summary", expanded=True):
        st.json(summ)
    if session.db_error:
        st.warning(f"Some database writes failed: {session.db_error}")


# --------------------------------------------------------------- analytics page
def analytics_page(db):
    st.title("📊 Traffic Analytics & Reports")
    sessions = db.list_sessions()
    if sessions.empty:
        st.info("No data yet. Run an analysis from **Live Monitoring** first.")
        return

    options = {"All sessions": None}
    for _, r in sessions.iterrows():
        options[f"#{r['id']} · {r['source']} · {r['started_at']:%Y-%m-%d %H:%M} · {r['total_vehicles'] or 0} vehicles"] = int(r["id"])
    c1, c2 = st.columns([3, 1.4])
    choice = c1.selectbox("Session", list(options))
    gran = c2.radio("Group by", ["Minute", "Hour", "Day"], index=1, horizontal=True)
    sid = options[choice]

    events, log, wrong = db.get_events(sid), db.get_traffic_log(sid), db.get_wrong_way(sid)
    summary = an.build_summary(events, log, wrong)
    table = an.counts_by_period(events, gran)

    cols = st.columns(6)
    for col, key in zip(cols, ["Total vehicles", "Cars", "Bikes", "Buses", "Trucks", "Wrong-way events"]):
        col.metric(key, summary[key])
    st.caption(f"Peak hour: **{summary['Peak hour']}**")

    figs = [an.fig_counts_by_period(table, gran), an.fig_density_timeline(log),
            an.fig_congestion_share(log), an.fig_vehicle_mix(events), an.fig_speed(log)]
    _stretch(st.plotly_chart, figs[0])
    _stretch(st.plotly_chart, figs[1])
    a, b = st.columns(2)
    with a:
        _stretch(st.plotly_chart, figs[2])
    with b:
        _stretch(st.plotly_chart, figs[3])
    with st.expander("Average speed over time"):
        _stretch(st.plotly_chart, figs[4])

    st.subheader("🚨 Wrong-way events")
    if wrong.empty:
        st.success("No wrong-way driving recorded.")
    else:
        _stretch(st.dataframe, wrong.drop(columns=["snapshot_path"]))
        imgs = [p for p in wrong["snapshot_path"].dropna() if Path(p).exists()]
        for col, p in zip(st.columns(max(len(imgs[:3]), 1)), imgs[:3]):
            col.image(p, caption=Path(p).name)

    st.subheader(f"Traffic by {gran.lower()}")
    _stretch(st.dataframe, table)

    st.subheader("⬇ Reports")
    html = an.build_html_report("Smart Traffic Analytics Report", summary, figs,
                                {f"Traffic by {gran.lower()}": table, "Wrong-way events": wrong.drop(columns=["snapshot_path"])})
    d1, d2, d3, d4 = st.columns(4)
    d1.download_button("HTML report", html, "traffic_report.html", "text/html")
    d2.download_button(f"CSV · by {gran.lower()}", table.to_csv(index=False), "traffic_by_period.csv", "text/csv")
    d3.download_button("CSV · all vehicle events", events.to_csv(index=False), "vehicle_events.csv", "text/csv")
    if d4.button("💾 Save to reports/ folder"):
        paths = an.save_report(html, table, events)
        st.success("Saved: " + ", ".join(p.name for p in paths.values()))


# --------------------------------------------------------------- main
db = get_db()
st.sidebar.title("🚦 Smart Traffic")
page = st.sidebar.radio("Navigate", ["Live Monitoring", "Analytics & Reports"])
if db.backend == "mysql":
    st.sidebar.success(f"Database: MySQL ({config.MYSQL['database']})")
else:
    st.sidebar.warning("Database: local SQLite fallback. MySQL not reachable - see README to enable it.")
st.sidebar.divider()

if page == "Live Monitoring":
    live_page(db)
else:
    analytics_page(db)
