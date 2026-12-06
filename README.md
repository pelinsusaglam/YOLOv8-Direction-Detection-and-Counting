# Direction Detection & Counting

Real-time vehicle detection, multi-object tracking, movement direction estimation, and directional line-crossing counting built with **YOLOv8**, **ByteTrack**, and **OpenCV**.

Includes an interactive **ROI & Counting-Line Selector** (`select_roi.py`) for defining custom Region of Interest polygons and directional gates on any video, paired with a standalone **Direction Detection & Counting Pipeline** (`detect_and_count.py`).

---

## Demo Output

### 1. Interactive ROI & Directional Gate Setup (`select_roi.py`)
Define polygon Regions of Interest (ROIs) and directional counting lines with live normal vectors indicating `Inbound (+)` vs `Outbound (-)` flow:

![ROI and Counting Line Setup](assets/roi_example.png)

### 2. Real-Time Tracking, Direction Estimation & Bidirectional Counting (`detect_and_count.py`)
Tracked objects display their unique ID, vehicle class, 8-way compass movement direction (`N`, `NE`, `E`, `SE`, `S`, `SW`, `W`, `NW`), motion trajectory trail, and crossing direction:

| Outbound / Northbound Crossing | Bidirectional Multi-Lane Traffic |
| :---: | :---: |
| ![Outbound vehicle crossing](assets/demo_frame_1.jpg) | ![Bidirectional counting](assets/demo_frame_2.jpg) |

> **Sample Run (`yolov8n.pt` on `vehicles.mp4`, 538 frames @ 1280×720):**
> Counted **9** vehicles (**7 Southbound Inbound**, **2 Northbound Outbound**; **7 cars**, **2 trucks**) with zero wrong-way false positives.

---

## Features

- **YOLOv8 + ByteTrack Multi-Object Tracking:** Persistent vehicle IDs across frames (`car`, `motorcycle`, `bus`, `truck` by default, configurable via `--classes`).
- **8-Way Direction Classification:** Estimates each tracked object's heading vector from its smoothed centroid trajectory (`N`, `NE`, `E`, `SE`, `S`, `SW`, `W`, `NW`, or `Stationary`).
- **Directional Line-Crossing Counting:** Uses 2D cross-product orientation and finite segment-intersection checks so each `track_id` is counted once per gate in its exact crossing direction (`Inbound` / `Outbound`).
- **ROI Polygon Filtering:** Optionally restrict tracking and counting inside a user-defined polygon region.
- **Standalone Local OpenCV Tooling:** Converted from Google Colab into clean, modular Python CLI scripts with automatic resolution scaling and JSON summary export.
- **Unit-Tested Geometry Core:** Core intersection, orientation, polygon containment, and heading logic verified with `pytest`.

---

## Project Structure

```text
Direction-Detection-and-Counting/
├── src/
│   ├── __init__.py
│   └── geometry.py         # Line-crossing math, 8-way heading, point-in-polygon
├── tests/
│   └── test_geometry.py    # Unit tests for geometry & config scaling
├── assets/                 # Demo previews used in README
│   ├── roi_example.png
│   ├── demo_frame_1.jpg
│   └── demo_frame_2.jpg
├── inference/              # Place local input videos here
├── select_roi.py           # Interactive ROI polygon & counting-line annotator
├── detect_and_count.py     # Main YOLOv8 + ByteTrack counting pipeline
├── roi_config.json         # Sample ROI & bidirectional counting-line configuration
├── requirements.txt        # Python dependencies
└── .gitignore
```

---

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/pelinsusaglam/Direction-Detection-and-Counting.git
   cd Direction-Detection-and-Counting
   ```

2. **Create a virtual environment (Python 3.10+ recommended)**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download a sample traffic video** (optional, for testing the demo)
   ```bash
   mkdir -p inference
   curl -L -o inference/vehicles.mp4 https://media.roboflow.com/supervision/video-examples/vehicles.mp4
   ```

---

## Usage

### Step 1: Select ROI & Counting Lines (Optional)
Use the included `roi_config.json` for the sample video, or create your own interactively:

```bash
python select_roi.py --source inference/vehicles.mp4 --output-image roi.png --output-config roi_config.json
```

**Interactive Controls:**
- **Left-Click:** Add polygon vertex (in `polygon` mode) or start/end point of a counting line (in `line` mode)
- **`m`:** Toggle between `line` and `polygon` modes
- **Right-Click / `z`:** Undo last point or line
- **`r`:** Reset all annotations
- **`s` / `Enter` / `ESC`:** Save `roi.png` and `roi_config.json`, then exit
- **`q`:** Quit without saving

To render a preview image headlessly from an existing config:
```bash
python select_roi.py --source inference/vehicles.mp4 --load-config roi_config.json --output-image roi.png --render-only
```

### Step 2: Run Direction Detection & Counting

Run headlessly and save both the annotated video and JSON summary:
```bash
python detect_and_count.py \
  --source inference/vehicles.mp4 \
  --config roi_config.json \
  --output output/result.mp4 \
  --save-summary output/summary.json
```

Run with live preview window (`--show`):
```bash
python detect_and_count.py --source inference/vehicles.mp4 --config roi_config.json --show
```

**Useful CLI Options:**
- `--model yolov8n.pt` — Ultralytics YOLO model weights (auto-downloaded if not present)
- `--conf 0.35` — Detection confidence threshold
- `--classes 2 3 5 7` — COCO class IDs to track (`2`: car, `3`: motorcycle, `5`: bus, `7`: truck)
- `--width 1280` — Processing frame width (`0` keeps native resolution; `roi_config.json` coordinates scale automatically)
- `--ignore-roi-polygon` — Disable polygon filtering while keeping counting lines active

---

## Running Tests

```bash
pytest -v
```

---

## How It Works

1. **Detection & Tracking:** Each frame is processed by Ultralytics `YOLO.track(..., persist=True, tracker="bytetrack.yaml")` to produce stable bounding boxes, class labels, and `track_id`s.
2. **Trajectory & Direction Estimation:** Each track maintains a sliding window of centroid `(x, y)` positions. The displacement vector `(dx, dy)` over recent frames is mapped to an 8-sector compass direction (`N` through `NW`).
3. **Finite Gate Crossing:** For each configured `CountingLine(p1, p2)`, consecutive track centroids `(prev, curr)` are tested for opposite-side cross products `(p2 - p1) × (pt - p1)` and finite segment intersection, classifying crossings into `positive_label` or `negative_label` without double-counting.
