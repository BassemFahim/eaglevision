# 🦅 EagleVision — Equipment Utilization & Activity Classification

> Real-time computer vision pipeline for construction equipment monitoring.  
> Detects ACTIVE/INACTIVE states, classifies work activities, and streams live analytics through Apache Kafka to a Streamlit dashboard.

---

## 📋 Table of Contents

- [System Architecture](#system-architecture)
- [Features](#features)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Service Details](#service-details)
- [Training Your Own Model](#training-your-own-model)
- [Configuration](#configuration)
- [Technical Write-up](#technical-write-up)
- [Demo](#demo)

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          VIDEO INPUT                                 │
│                    (MP4 file / RTSP stream)                          │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        CV MICROSERVICE                               │
│                                                                      │
│  ┌─────────────────┐  ┌─────────────────┐  ┌────────────────────┐  │
│  │  YOLOv8          │  │ Optical Flow     │  │  C3D Classifier    │  │
│  │  Detection       │  │ (Farneback)      │  │  (R3D-18)          │  │
│  │  + Tracker       │  │ Region Analyzer  │  │  16-frame clips    │  │
│  └────────┬─────────┘  └────────┬────────┘  └────────┬───────────┘  │
│           │                     │                     │              │
│           └─────────────────────┴─────────────────────┘             │
│                                 │                                    │
│                    ┌────────────▼───────────┐                       │
│                    │   Time Tracker          │                       │
│                    │   Utilization Counter   │                       │
│                    └────────────┬───────────┘                       │
└─────────────────────────────────┼───────────────────────────────────┘
                                  │ JSON payload
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      APACHE KAFKA BROKER                             │
│                    topic: equipment-events                           │
└──────────────────────┬──────────────────────┬───────────────────────┘
                       │                      │
              ┌────────▼────────┐   ┌─────────▼────────┐
              │ Analytics       │   │ UI Consumer       │
              │ Consumer        │   │ (Streamlit)       │
              │                 │   │                   │
              │ TimescaleDB /   │   │ Live dashboard    │
              │ PostgreSQL      │   │ port 8501         │
              └─────────────────┘   └───────────────────┘
```

### Kafka Payload Format

```json
{
  "frame_id": 450,
  "equipment_id": "EX-001",
  "equipment_class": "excavator",
  "timestamp": "00:00:15.000",
  "utilization": {
    "current_state": "ACTIVE",
    "current_activity": "DIGGING",
    "motion_source": "arm_only"
  },
  "time_analytics": {
    "total_tracked_seconds": 15.0,
    "total_active_seconds": 12.5,
    "total_idle_seconds": 2.5,
    "utilization_percent": 83.3
  }
}
```

---

## Features

- **Real-time equipment detection** using YOLOv8 with multi-object tracking
- **Articulated motion detection** — correctly marks an excavator ACTIVE even when only its arm moves (tracks stationary)
- **Dual motion algorithm** — Optical Flow (ACTIVE/INACTIVE) + C3D/R3D-18 (activity classification) running in parallel
- **Activity classification** — Digging, Swinging/Loading, Dumping, Waiting
- **Live utilization metrics** — per-machine working time, idle time, and utilization percentage
- **Kafka streaming** — fully decoupled microservices communicating via message broker
- **TimescaleDB persistence** — all events stored as time-series for historical analysis
- **Streamlit dashboard** — live video feed with bounding boxes + utilization counters

---

## Project Structure

```
eaglevision/
├── .env                          # Environment variables (secrets)
├── docker-compose.yml            # Orchestrates all services
├── README.md
├── .gitignore
│
├── cv_service/                   # Computer Vision microservice
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py                   # Pipeline entry point
│   ├── detector/
│   │   ├── yolo_detector.py      # YOLOv8 detection wrapper
│   │   └── tracker.py            # IoU-based multi-object tracker
│   ├── motion/
│   │   ├── optical_flow.py       # Farneback dense optical flow
│   │   └── region_analyzer.py   # Sub-region articulated motion
│   ├── activity/
│   │   ├── c3d_classifier.py     # R3D-18 spatio-temporal classifier
│   │   └── frame_buffer.py       # Sliding clip buffer per machine
│   ├── producer/
│   │   └── kafka_producer.py     # Publishes JSON events to Kafka
│   ├── utils/
│   │   ├── config.py             # Environment-based configuration
│   │   └── time_tracker.py       # Per-machine utilization counters
│   └── weights/                  # Store trained .pth files here
│
├── analytics_service/            # Kafka → TimescaleDB consumer
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py
│   └── db/
│       ├── models.py             # SQLAlchemy ORM models
│       ├── writer.py             # TimescaleDB write logic
│       └── consumer.py           # Kafka consumer loop
│
├── ui_service/                   # Streamlit dashboard
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app.py                    # Main dashboard
│   └── components/
│       ├── stats_panel.py        # Utilization metrics panel
│       └── video_panel.py        # Annotated video feed
│
└── training/                     # Offline model training
    ├── download_videos.py        # yt-dlp YouTube downloader
    ├── clip_extractor.py         # FFmpeg clip splitter + labeler
    ├── dataset.py                # PyTorch Dataset class
    ├── train_c3d.py              # R3D-18 fine-tuning script
    └── evaluate.py               # Model evaluation + confusion matrix
```

---

## Quick Start

### Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.10+ | Runtime |
| Docker Desktop | 24+ | Runs Kafka, DB, services |
| Git | any | Version control |
| NVIDIA GPU | optional | Faster training/inference |

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/eaglevision.git
cd eaglevision
```

### 2. Create environment file

```bash
cp .env.example .env
# Edit .env if you need to change ports or passwords
```

### 3. Add your input video

```bash
mkdir -p data
cp /path/to/your/construction_video.mp4 data/input.mp4
```

### 4. (Optional) Add trained model weights

If you have pre-trained weights, copy them to:
```bash
cp c3d_construction.pth cv_service/weights/
```
If no weights file is present, the system uses the R3D-18 backbone pretrained on Kinetics-400 (activity labels will be less accurate until fine-tuned).

### 5. Start all services

```bash
docker compose up --build
```

This starts:
- Zookeeper (port 2181)
- Kafka broker (port 9092)
- TimescaleDB (port 5432)
- CV service (processes video, publishes to Kafka)
- Analytics service (consumes Kafka, writes to DB)
- Streamlit dashboard (port **8501**)

### 6. Open the dashboard

```bash
open http://localhost:8501
```

### Stop everything

```bash
docker compose down
# To also wipe the database volume:
docker compose down -v
```

---

## Service Details

### CV Service

Runs the full computer vision pipeline frame-by-frame:

1. **YOLOv8** detects equipment bounding boxes
2. **SimpleTracker** assigns stable IDs using IoU matching across frames
3. **Farneback optical flow** computes dense motion magnitude map
4. **RegionAnalyzer** splits each bounding box into upper (arm/bucket) and lower (tracks/chassis) halves to detect articulated motion
5. **C3D Classifier** processes 16-frame clips to label the activity
6. **TimeTracker** accumulates per-machine active/idle seconds
7. **KafkaProducer** publishes the complete JSON event

### Analytics Service

Kafka consumer that writes every event to TimescaleDB. Enables:
- Historical utilization queries
- Shift-level reporting
- Trend analysis over days/weeks

### UI Service

Streamlit dashboard consuming Kafka in real-time:
- Live machine status (ACTIVE / INACTIVE) with color coding
- Current activity label per machine
- Running counters: Total Working Time, Total Idle Time, Utilization %

---

## Training Your Own Model

### Step 1 — Download training videos

```bash
source .venv/bin/activate
python training/download_videos.py
```

### Step 2 — Extract labeled clips

Edit timestamps in `training/clip_extractor.py` to match your videos, then:

```bash
python training/clip_extractor.py
```

This creates:
```
training/data/clips/
├── digging/
├── swinging_loading/
├── dumping/
└── waiting/
```

### Step 3 — Train

```bash
python training/train_c3d.py
```

Trained weights are saved to `cv_service/weights/c3d_construction.pth`.

### Step 4 — Evaluate

```bash
python training/evaluate.py
```

---

## Configuration

All settings are controlled via `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `VIDEO_PATH` | `/data/input.mp4` | Path to input video inside container |
| `YOLO_MODEL` | `yolov8m.pt` | YOLOv8 model variant (n/s/m/l/x) |
| `C3D_WEIGHTS` | `None` | Path to fine-tuned R3D-18 weights |
| `MOTION_THRESHOLD` | `1.5` | Optical flow magnitude threshold for ACTIVE |
| `CLASSIFY_EVERY_N_FRAMES` | `8` | Run C3D classifier every N frames |
| `KAFKA_SERVERS` | `kafka:9092` | Kafka bootstrap servers |
| `KAFKA_TOPIC` | `equipment-events` | Kafka topic name |
| `POSTGRES_DB` | `eaglevision` | Database name |
| `DB_URL` | see .env | Full PostgreSQL connection string |

---

## Technical Write-up

### How Articulated Motion Detection Works

The core challenge: an excavator digging has its **arm and bucket moving** while its **tracks remain completely stationary**. A naive whole-bbox optical flow average would undercount this motion and incorrectly mark the machine as INACTIVE.

**Solution — Region-Based Motion Analysis:**

Each detected bounding box is split into two horizontal halves:

```
┌─────────────────────────┐
│     UPPER REGION        │  ← arm, boom, bucket
│  (arm / attachment)     │
├─────────────────────────┤
│     LOWER REGION        │  ← tracks, chassis
│  (tracks / chassis)     │
└─────────────────────────┘
```

The Farneback optical flow is computed on the full frame, producing a dense **magnitude map** (every pixel gets a motion score). We then independently threshold the mean magnitude in each region:

| Upper active | Lower active | Result | motion_source |
|:---:|:---:|:---:|:---:|
| ✅ | ✅ | ACTIVE | `full` |
| ✅ | ❌ | **ACTIVE** | `arm_only` ← key case |
| ❌ | ✅ | ACTIVE | `tracks_only` |
| ❌ | ❌ | INACTIVE | `none` |

The `arm_only` case is the critical detection — it correctly marks a digging excavator as ACTIVE even with zero track movement. The `motion_source` field is published to Kafka so the UI can show why a machine is active.

### How Activity Classification Works

Activity labels (Digging, Swinging/Loading, Dumping, Waiting) require understanding **sequences of motion**, not single frames. A single frame cannot distinguish "arm moving left while swinging" from "arm moving left at the start of a dump."

**Solution — C3D / R3D-18 Spatio-Temporal Classification:**

R3D-18 (3D ResNet-18) extends standard 2D convolutions to **3D (width × height × time)**, allowing the network to learn motion patterns across a 16-frame clip:

```
16 frames  →  R3D-18 backbone  →  4-class softmax
(112×112)     (3D convolutions)   [DIG, SWING, DUMP, WAIT]
```

Per-machine **FrameBuffers** maintain a sliding window of the last 16 ROI crops. Classification runs every 8 frames (not every frame) to balance accuracy vs. compute cost. Between classifications, the last label is reused.

**Transfer learning strategy:** R3D-18 is pre-trained on Kinetics-400 (general human action recognition). We replace the final FC layer with a 4-class head and fine-tune on domain-specific construction clips. This lets us train accurately with relatively few labeled examples (~50–100 clips per class).

### Design Trade-offs

| Decision | Choice | Alternative | Reason |
|----------|--------|-------------|--------|
| Detection model | YOLOv8m | Faster RCNN | Better speed/accuracy balance for real-time |
| Motion analysis | Farneback optical flow | Frame differencing | More robust to lighting changes and camera shake |
| Temporal model | R3D-18 | LSTM on CNN features | 3D convolutions capture local spatio-temporal patterns better |
| Region split | Fixed upper/lower halves | Pose estimation keypoints | No extra model dependency; works without labeled keypoints |
| Message broker | Apache Kafka | Redis Pub/Sub | Durable log enables replay, multiple consumers, and historical queries |
| Time-series DB | TimescaleDB | InfluxDB | PostgreSQL-compatible; easier SQL querying for reporting |
| Classification frequency | Every 8 frames | Every frame | R3D-18 is expensive; 8-frame cadence at 25fps = ~3 classifications/sec, sufficient for smooth display |
| Tracker | IoU-based custom | DeepSORT / ByteTrack | Zero extra dependency; sufficient for low-density construction scenes |

---

## Demo

See `demo/` folder for:
- `demo.gif` — screen recording of the dashboard updating in real-time
![Construction Equipment Tracker Demo](demo\construction_tracker.gif.gif)
---