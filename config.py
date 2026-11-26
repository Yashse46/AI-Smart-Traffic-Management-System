"""Central configuration for the AI Smart Traffic Management System."""
import os
from pathlib import Path

# ----------------------------------------------------------------- paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"
SNAPSHOT_DIR = OUTPUT_DIR / "wrong_way"
for _d in (MODEL_DIR, UPLOAD_DIR, OUTPUT_DIR, REPORT_DIR, SNAPSHOT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- model
MODEL_NAME = "yolo11n.pt"            # nano model - ideal for RTX 3050 (4 GB)
MODEL_PATH = MODEL_DIR / MODEL_NAME  # auto-downloaded on first run
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.50
IMG_SIZE = 640
TRACKER_CONFIG = "bytetrack.yaml"    # or "botsort.yaml"
MAX_FRAME_WIDTH = 960                # frames wider than this are downscaled for speed

# COCO class ids -> display names
VEHICLE_CLASSES = {2: "Car", 3: "Bike", 5: "Bus", 7: "Truck"}
CLASS_COLORS = {                     # BGR
    "Car": (0, 200, 0),
    "Bike": (255, 160, 0),
    "Bus": (0, 165, 255),
    "Truck": (200, 0, 200),
}

# ------------------------------------------------- traffic geometry (relative)
COUNT_LINE_POSITION = 0.60           # 0-1: where the counting line sits in the frame
ROI_TOP = 0.30                       # monitoring zone starts at 30 % of frame height
EXPECTED_DIRECTION = (0, 1)          # legal flow in the image: (dx, dy). (0,1)=top->bottom

# ----------------------------------------------------------------- congestion
CONGESTION = {
    "medium_count": 8,               # vehicles in zone -> MEDIUM
    "high_count": 15,                # vehicles in zone AND slow -> HIGH
    "slow_speed": 0.06,              # frame-heights per second; below = "slow"
    "smoothing_seconds": 2,
}

# ----------------------------------------------------------------- wrong way
WRONG_WAY = {
    "history": 20,                   # trajectory frames used
    "min_displacement_px": 25,       # ignore parked / jittering vehicles
    "cos_threshold": -0.5,           # cosine similarity below this = opposite direction
    "frames_required": 8,            # consecutive frames before alert
}

LOG_INTERVAL_SECONDS = 1             # how often a density row is written to the DB

# ----------------------------------------------------------------- database
# "auto" = try MySQL, fall back to a local SQLite file if MySQL is unreachable.
# "mysql" = MySQL only (raise on failure).  "sqlite" = SQLite only.
DB_BACKEND = os.getenv("DB_BACKEND", "auto")
MYSQL = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "3306")),
    "user": os.getenv("DB_USER", "root"),
    "password": os.getenv("DB_PASSWORD", ""),
    "database": os.getenv("DB_NAME", "smart_traffic"),
}
SQLITE_PATH = BASE_DIR / "traffic.db"
