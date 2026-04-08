# Technical Write-up: EagleVision Design Decisions

## 1. Articulated Motion Detection — The "Arm-Only" Problem

### The Challenge

Construction equipment like excavators has **articulated parts** — the arm, boom, and bucket
can move independently from the machine's chassis and tracks. A naive approach (compute mean
optical flow over the full bounding box) fails here:

- Excavator digging: arm moving vigorously, tracks **completely still**
- Full-bbox mean motion: LOW → machine incorrectly marked **INACTIVE**

This is the hardest requirement in the assessment and the one most solutions get wrong.

### Our Solution: Region-Based Motion Analysis

We divide each bounding box into **two horizontal sub-regions** before thresholding:

```
Bounding box (y1 → y2):

  y1 ┌────────────────────────────┐
     │         UPPER HALF         │  ← arm, boom, bucket, cab
     │   mean_upper = avg(flow)   │
  ym ├────────────────────────────┤
     │         LOWER HALF         │  ← tracks, chassis, undercarriage
     │   mean_lower = avg(flow)   │
  y2 └────────────────────────────┘
```

**Decision table:**

| upper > threshold | lower > threshold | State    | motion_source  |
|:-----------------:|:-----------------:|----------|----------------|
| ✅ Yes            | ✅ Yes            | ACTIVE   | `full`         |
| ✅ Yes            | ❌ No             | **ACTIVE** | `arm_only` ← key |
| ❌ No             | ✅ Yes            | ACTIVE   | `tracks_only`  |
| ❌ No             | ❌ No             | INACTIVE | `none`         |

The `arm_only` row is the critical fix. An excavator digging scores high motion in the upper
region (arm sweeping), and **even with zero lower-region motion, the machine is ACTIVE**.

### Why Farneback Over Frame Differencing

| Property | Farneback | Frame diff |
|----------|-----------|------------|
| Lighting robustness | High — works with gradual illumination changes | Low — shadow changes trigger false positives |
| Camera shake | Tolerant — flow captures whole-frame shift | Sensitive — shake looks like motion everywhere |
| Dense output | Yes — per-pixel magnitude map | Yes |
| Directional info | Yes — used for future trajectory features | No |
| Compute cost | ~3ms/frame on CPU | <1ms/frame |

The 2ms extra cost per frame is worth the robustness on outdoor construction sites.

---

## 2. Activity Classification — How C3D Works

### Why Single-Frame Classification Fails

A single frame cannot distinguish these activities:

- **Digging** vs **Swinging**: the arm is in nearly identical positions mid-swing
- **Swinging/Loading** vs **Dumping**: visually very similar at peak swing

Activity is defined by **motion trajectory over time**, not by appearance at an instant.

### R3D-18 (Modern C3D Equivalent)

We use **R3D-18** (3D ResNet-18), which extends standard 2D image convolutions to
**3D spatio-temporal convolutions** that process width × height × time simultaneously:

```
Input: 16 frames × 112×112 pixels × 3 channels
       ↓
   3D Conv Layer 1    (learns local motion edges)
       ↓
   3D Conv Layer 2    (learns motion patterns)
       ↓
   3D Conv Layer 3-4  (learns activity semantics)
       ↓
   Global Average Pool
       ↓
   FC(512 → 4)        (4 activity classes)
       ↓
   Softmax → [DIGGING, SWINGING_LOADING, DUMPING, WAITING]
```

The 3D kernels naturally learn things like "arm moving downward consistently for N frames"
(digging) vs "arm moving in a lateral arc" (swinging/loading).

### Transfer Learning Strategy

R3D-18 is pre-trained on **Kinetics-400** (400 human action classes). We:

1. Load Kinetics-400 weights (strong motion feature extractors already learned)
2. Replace the final `FC(512 → 400)` with `FC(512 → 4)`
3. Fine-tune the entire network at a low learning rate (1e-4)
4. Use StepLR scheduler (halve LR every 10 epochs)

This means we need far fewer labeled construction clips (~50-100 per class) than training
from scratch (~1000+).

### Per-Machine Frame Buffers

Each tracked machine maintains its own **sliding FrameBuffer** of 16 ROI crops:

```
Frame 1:  [crop_1]
Frame 2:  [crop_1, crop_2]
...
Frame 16: [crop_1 ... crop_16]  ← classify here
Frame 17: [crop_2 ... crop_17]  ← sliding window
```

Classification runs **every 8 frames** (not every frame) because:
- R3D-18 inference on CPU takes ~80-120ms
- At 25fps, running every 8 frames = ~3 classifications/sec
- Human visual perception of activity changes at ~1-2 Hz — this is more than sufficient
- Between classifications, the **last label is reused** (negligible latency effect on UI)

---

## 3. System Architecture Trade-offs

### Kafka as the Message Backbone

**Why Kafka over a direct database write or Redis pub/sub:**

| Property | Kafka | Direct DB write | Redis pub/sub |
|----------|-------|-----------------|---------------|
| Decoupling | Full — CV doesn't know about consumers | Tight coupling | Full |
| Replay / rewind | Yes — consumers can re-read history | No | No |
| Multiple consumers | Yes — each gets independent offset | No | No (fire-and-forget) |
| Durability | Disk-persisted | Disk-persisted | Memory only (default) |
| Throughput | Very high | Medium | Very high |

Kafka lets us add a new consumer (e.g. an alerting service) without touching the CV code.
It also allows replaying the same video run for debugging.

### TimescaleDB for Time-Series Data

Every equipment event has a timestamp — this is inherently time-series data.
TimescaleDB adds automatic **time-based partitioning** (hypertables) on top of PostgreSQL,
making queries like "utilization per hour over the last 7 days" dramatically faster.

It is also PostgreSQL-compatible, so any standard SQL tool or BI dashboard (Grafana,
Metabase) can connect directly.

### Fixed Upper/Lower Split vs. Pose Estimation

A more sophisticated approach would use **pose estimation keypoints** (e.g. SAM or a
custom excavator skeleton model) to locate the exact arm joints and measure their motion
independently. We chose the fixed-split approach because:

- **No extra model dependency** — pose estimation models add 200-500ms per frame
- **No training data needed** — keypoint models require annotated joint locations
- **Sufficient accuracy** — for excavators and similar construction equipment, the arm is
  almost always in the upper ~50% of the bounding box during operation
- **Easily configurable** — the split ratio can be tuned per equipment class

The trade-off: the fixed split fails for equipment where the "active part" is not reliably
in the upper half (e.g. a road roller where the drum is at the bottom). This can be
addressed by making the split ratio a per-class configuration parameter.

### Microservices vs. Monolith

We chose **three separate microservices** (cv, analytics, ui) over a single process:

- **Independent scaling** — the CV service can run on a GPU machine while the UI runs
  anywhere
- **Independent restart** — if Streamlit crashes, video processing continues uninterrupted
- **Language flexibility** — the UI could be replaced with a Node.js frontend without
  touching the CV code
- **Clear boundaries** — each service has exactly one responsibility

The trade-off is operational complexity (Docker Compose, network configuration, health
checks). For a production deployment this is worth it; for a local demo, `docker compose up`
hides all of this complexity.

---

## 4. Known Limitations and Future Improvements

| Limitation | Proposed improvement |
|------------|---------------------|
| Fixed upper/lower split | Per-class split ratio configuration |
| IoU tracker loses IDs on occlusion | Replace with ByteTrack or BoT-SORT |
| No GPU inference in Docker by default | Add NVIDIA runtime to Dockerfile |
| Activity classifier needs fine-tuning data | Active learning loop with Label Studio |
| Single video file input | Add RTSP stream support for live cameras |
| No authentication on dashboard | Add Streamlit authentication |