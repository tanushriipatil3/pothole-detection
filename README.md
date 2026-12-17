# Real-Time Pothole & Crack Detection System

Live road damage instance segmentation (`pothole` and `crack`) using a custom-trained **YOLOv8s-seg** model, real-time mobile camera scanner with GPS reporting, duplicate-report suppression, and an interactive Leaflet map dashboard.

## Features
- **Live Phone Camera Scanner (`/camera`):** Streams live segmentation masks (`>= 5 FPS` at 320px/416px) with confidence, severity, GPS accuracy indicator, and live walked-distance tracker.
- **Instant Map Dashboard (`/`):** Real-time updates via Server-Sent Events (`/events`) + 2s polling fallback, clickable pins showing masked photo, damage type, severity, confidence, timestamp, and coordinates.
- **Photo Upload & REST API (`POST /predict`):** Accepts an image (and optional `lat`/`lon` or `latitude`/`longitude`) and returns JSON detections with polygon masks, confidence, severity, and mask area %.
- **Bonus Features Implemented:**
  - **Offline Mode:** Queues GPS-tagged detections in browser `IndexedDB` when internet drops and auto-syncs once reconnected.
  - **Privacy Blur:** Automatically blurs detected faces and vehicle license plates (OpenCV Haar cascades) on saved report photos.
  - **Road Health Map:** Toggleable severity-weighted road corridor overlay coloring road segments green / orange / red based on damage density and severity.
  - **Mobile-Friendly UI:** Responsive dashboard and touch-friendly scanner layout.

---

## Setup & Deployment

### Local Setup
```bash
pip install -r requirements.txt

# Optional: export OpenVINO for faster CPU inference
yolo export model=best.pt format=openvino dynamic=True

uvicorn app:app --host 0.0.0.0 --port 7860
```
Open `http://localhost:7860` for the dashboard or `http://localhost:7860/camera` for the scanner.

> **Note on HTTPS:** Mobile browsers require HTTPS (`isSecureContext`) for camera (`getUserMedia`) and GPS (`geolocation`). For remote phone testing over a local server, use a tunnel (`cloudflared tunnel --url http://localhost:7860`) or deploy the included `Dockerfile` to **Hugging Face Spaces (Docker SDK, port 7860)** or **Render**.

### Docker / Hugging Face Spaces Deployment
The included `Dockerfile` installs CPU PyTorch + dependencies and launches `uvicorn app:app --host 0.0.0.0 --port 7860`:
```bash
docker build -t pothole-detector .
docker run -p 7860:7860 pothole-detector
```

### API Reference (`POST /predict`)
- **Form fields:**
  - `image` (file, required): Road image (`.jpg`, `.png`)
  - `lat`, `lon` (float, optional; `latitude`/`longitude` also accepted)
  - `report` (bool, default `false`): Persist new report with GPS if not duplicate
  - `draw` (bool, default `true`): Include base64 annotated mask image in response
  - `imgsz` (int, optional): Inference resolution (`320` default for live stream, `640` default for photo upload)
- **Example:**
```bash
curl -X POST http://localhost:7860/predict \
  -F "image=@road.jpg" \
  -F "lat=21.1458" \
  -F "lon=79.0882"
```

---

## Datasets & Preparation

### Datasets Used & Licenses
| Dataset | Class | Size | License | Why Chosen |
|---|---|---|---|---|
| **Potholes Detection Segmentation (Roboflow)** | `pothole` (`0`) | 780 images | CC BY 4.0 | Diverse street-level pothole perspectives with polygon masks |
| **keremberke/pothole-segmentation (Hugging Face)** | `pothole` (`0`) | 90 images | CC BY 4.0 | Additional lighting/road surface variety in COCO polygon format |
| **DeepCrack** | `crack` (`1`) | 537 images | Non-commercial research & education only | Pixel-accurate binary crack masks across varied asphalt & concrete textures |

### How They Were Combined (`training/prepare_data.py`)
```bash
python training/prepare_data.py --coco raw/pothole --masks raw/deepcrack --out dataset
python training/train.py
```
1. **Split before augmentation (70% train / 20% val / 10% test):** Each source dataset is split independently (`seed=42`) grouped by source image stem (`group_key()`) so augmented Roboflow `.rf.` variants or cropped patches never leak across train/val/test.
2. **Unified YOLO-seg labels:** COCO polygons map to class `0` (`pothole`); DeepCrack binary masks (`> 127`) are dilated (`3x3`) before `cv2.findContours` (`area > 50`) and mapped to class `1` (`crack`).

---

## Model Training & Results

- **Model:** `YOLOv8s-seg` initialized from COCO pretrained weights (`yolov8s-seg.pt`), trained for **80 epochs** (`imgsz=640`, `batch=16`, `patience=20`) on Google Colab GPU.
- **Augmentations:** Horizontal flip (`fliplr=0.5`), mosaic (`1.0`, closed last 10 epochs), scale (`0.5`), brightness/HSV (`hsv_v=0.4`, `RandomBrightnessContrast(p=0.3)`), and walking motion blur (`MotionBlur(blur_limit=7, p=0.2)`).

### Held-Out Test Set Metrics (Per Class)
| Class | Mask mAP@50 | Mask mAP@50-95 | Notes |
|---|---|---|---|
| **pothole** | **75.7%** | **40.7%** | Strong boundary localization on compact road depressions |
| **crack** | **56.6%** | **27.5%** | Thin, elongated structures suffer steep IoU drops from 1–2 px boundary offsets |

Full epoch curves, confusion matrix analysis, and the known DeepCrack labelling quirk are documented in [training_report.md](training_report.md), alongside [results.png](results.png), [confusion_matrix.png](confusion_matrix.png), [val_predictions.jpg](val_predictions.jpg), and [best.pt](best.pt).

---

## Severity & Duplicate Suppression Logic

- **Severity (`app.py`):** Based on normalized mask polygon area relative to the frame:
  - `< 2%` frame area -> `minor`
  - `2% – 8%` frame area -> `moderate`
  - `>= 8%` frame area -> `severe`
- **No Duplicate Reports (3-Layer Guard):**
  1. **Per-class consecutive confirmation (`camera.html`):** Requires 2 consecutive frames detecting the same class (`pothole` or `crack`) before flagging `report=true`.
  2. **Temporal cooldown (`app.py`):** Suppresses repeat reports of the same class within `5 seconds` (`COOLDOWN_S=5`), preventing GPS jitter from logging duplicates while walking past one pothole.
  3. **Spatial-temporal geofence (`app.py`):** Suppresses any report of the same class within `8 metres` (`RADIUS_M=8`) of an existing report from the last `10 minutes` (`WINDOW_S=600`).

---

## Live Speed
- **Observed Live FPS:** `4.6 – 6.0 FPS` typical (`2 – 3 FPS` on congested mobile networks) using OpenVINO at `320 px` input with client-side `<canvas>` mask rendering (`draw=false`).

---

## Real Road Test (500 m+)

> **Action required before final submission:** Run a continuous **>= 500 m** walk on your deployed HTTPS live link using `/camera` (which now tracks walked metres live on-screen), record the **3–5 min side-by-side demo video**, and update the numbers below with your actual counts.

### Preliminary Short Walk (Pre-Fix Baseline)
- Distance: short, not measured (< 500 m)
- Ground truth damage passed: 2
- System found / missed / false alerts: 4–6 (duplicates before cooldown fix) / 2 / uncounted

### Final 500 m+ Submission Walk *(Update After Walk)*
- **Live URL (permanent deployment):(https://pothole-detection-1-kdsj.onrender.com)
- **Demo Video (3–5 min side-by-side):** https://drive.google.com/file/d/1KKEnpoGz18O1AO6h1J_HpwtJKJ5KARhK/view?usp=sharing *(update if re-recorded for 500 m walk)*
- **Distance Walked:** `___ m` *(must be >= 500 m)*
- **Actual Damage Passed:** `___` potholes, `___` cracks
- **System Found:** `___`
- **Missed:** `___`
- **Wrong Alerts (False Positives):** `___`
