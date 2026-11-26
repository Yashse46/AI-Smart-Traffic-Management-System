# 🚦 AI-Based Smart Traffic Management and Vehicle Analytics System (YOLO11)

Analyzes traffic from a **video file, webcam or RTSP/CCTV stream**: detects and tracks vehicles,
counts them, measures congestion, flags wrong-way driving, stores everything in **MySQL** and
shows live analytics in a **Streamlit + Plotly** dashboard.

| Feature | Implementation |
|---|---|
| Vehicle detection | YOLO11n (cars, buses, bikes, trucks) - `modules/detector.py` |
| Vehicle tracking | ByteTrack unique IDs + trajectory history - `modules/tracker.py` |
| Vehicle counting | Virtual line crossing, each ID counted once - `modules/vehicle_counter.py` |
| Traffic congestion | Zone density + smoothed speed -> LOW / MEDIUM / HIGH - `modules/congestion.py` |
| Wrong-way detection | Trajectory vs. legal direction (cosine similarity) - `modules/wrong_way.py` |
| Storage | MySQL (auto SQLite fallback) - `database/` |
| Analytics | Minute / hourly / daily charts, peak hour, downloadable HTML + CSV reports - `utils/analytics.py` |

## Folder structure
```
AI_Smart_Traffic_Management/
├── app.py                  Streamlit dashboard
├── config.py               all settings
├── detect.py               Phase 1 - standalone detection demo
├── run_pipeline.py         full pipeline without the dashboard
├── requirements.txt
├── models/                 yolo11n.pt (auto-downloaded)
├── modules/                detector, tracker, vehicle_counter, congestion, wrong_way, pipeline
├── database/               connection.py, schema.sql
├── utils/                  video_utils.py, analytics.py
├── tests/test_pipeline.py  GPU-free logic test
├── uploads/  outputs/  reports/
```

## 1 · Setup on Windows (PowerShell / VS Code terminal)
```powershell
cd AI_Smart_Traffic_Management
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Check the GPU:
```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU mode')"
```
If CUDA is `False`, install the CUDA build of PyTorch from the selector at https://pytorch.org/get-started/locally/
(choose Windows / Pip / your CUDA version), then re-run the check.

## 2 · Phase 1 test - plain detection
Save a sample video as `traffic.mp4` (e.g. from Pexels), then:
```powershell
python detect.py --video traffic.mp4 --show
```

## 3 · MySQL (optional but recommended)
1. Install MySQL Server and note the root password.
2. Set the credentials for the current terminal:
```powershell
$env:DB_USER="root"; $env:DB_PASSWORD="your_password"
```
(optional: `DB_HOST`, `DB_PORT`, `DB_NAME`). The app creates the `smart_traffic` database and all tables
automatically - or run `mysql -u root -p < database/schema.sql` yourself.
If MySQL is not reachable the app falls back to a local `traffic.db` (SQLite) so you can always demo it.
The sidebar shows which database is active.

## 4 · Run the dashboard
```powershell
streamlit run app.py
```
1. **Live Monitoring** -> choose Upload / Webcam / RTSP -> set traffic direction -> **Start analysis**.
2. **Analytics & Reports** -> choose a session, group by minute / hour / day, download the HTML or CSV report.

Headless alternative: `python run_pipeline.py --source traffic.mp4 --save-video`

## 5 · Calibrate for your camera (important for accuracy)
- **Legal traffic direction**: pick the direction vehicles move *in the video*. The counting line is drawn
  perpendicular to it. For a two-way road, set the direction of the carriageway you care about.
- **Counting line / zone**: sliders in the sidebar (defaults in `config.py`).
- **Congestion thresholds**: `MEDIUM when vehicles in zone >=` and `HIGH ... (and slow)`.
  HIGH needs both many vehicles *and* slow movement, so a busy-but-flowing highway is MEDIUM, not HIGH.
- **Speed on an RTX 3050 (4 GB)**: keep YOLO11n, use "Process every Nth frame" = 2, keep frames <= 960 px wide.
  For better accuracy try `yolo11s.pt` (change `MODEL_NAME` in `config.py`).
- Best results come from an elevated, fixed camera looking along the road.

## 6 · Test the logic without a GPU
```powershell
python tests/test_pipeline.py
```
Replays scripted trajectories on a synthetic video and checks counting, congestion, wrong-way detection,
database logging and report generation.

## How it works (for your viva)
1. **Detection** - YOLO11n finds vehicle classes (COCO ids 2, 3, 5, 7).
2. **Tracking** - ByteTrack gives each vehicle a persistent ID; we keep its recent path (bottom-centre of the box).
3. **Counting** - a vehicle is counted once when its path switches sides of the counting line.
4. **Congestion** - vehicles inside the monitored zone (smoothed over 2 s) + average speed in frame-heights/s.
5. **Wrong-way** - movement vector over the last ~20 frames is compared with the legal direction;
   cosine < -0.5 for 8 consecutive frames raises an alert and saves a snapshot.
6. **Storage & analytics** - counts, density samples and alerts go to MySQL; the dashboard aggregates them per
   minute / hour / day.

## Limitations & future work
Speed is relative (not km/h) until a camera homography is calibrated; night / heavy-rain footage needs a
custom-trained model; number-plate recognition, traffic-signal violation detection and edge deployment
(Jetson / TensorRT) are natural extensions.
