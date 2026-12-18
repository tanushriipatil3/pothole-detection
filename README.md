# Real-Time Pothole & Crack Detection System

Live road damage instance segmentation (`pothole` and `crack`) using a custom-trained **YOLOv8s-seg** model, real-time mobile camera scanner with GPS reporting, duplicate-report suppression, and an interactive Leaflet map dashboard.

## Features

- **Live Phone Camera Scanner (`/camera`):** Streams live segmentation masks with confidence, severity, GPS accuracy indicator, and walked-distance tracker.
- **Instant Map Dashboard (`/`):** Real-time updates via Server-Sent Events (`/events`) with a 2-second polling fallback. Clickable pins display masked photos, damage type, severity, confidence, timestamp, and coordinates.
- **Photo Upload & REST API (`POST /predict`):** Accepts images with optional GPS coordinates and returns JSON detections with polygon masks, confidence, severity, and mask area percentage.
- **Offline Mode:** Queues GPS-tagged detections in browser `IndexedDB` when internet connectivity drops and syncs them when connectivity returns.
- **Privacy Blur:** Blurs detected faces and vehicle license plates on saved report photos using OpenCV Haar cascades.
- **Road Health Map:** Toggleable severity-weighted road corridor overlay showing damage density using green, orange, and red indicators.
- **Mobile-Friendly UI:** Responsive dashboard and touch-friendly camera scanner.

---

## Live Demo

- **Dashboard:** https://pothole-detection-1-kdsj.onrender.com/
- **Camera Scanner:** https://pothole-detection-1-kdsj.onrender.com/camera

*Note: The deployed application may experience slower inference because of free-tier hosting limitations.*

---

## Setup & Deployment

### Local Setup

```bash
pip install -r requirements.txt

# Optional: Export OpenVINO for faster CPU inference
yolo export model=best.pt format=openvino dynamic=True

uvicorn app:app --host 0.0.0.0 --port 7860
```

Open:

- Dashboard: `http://localhost:7860`
- Camera: `http://localhost:7860/camera`

### HTTPS Requirement

Mobile browsers require HTTPS (`isSecureContext`) for camera access (`getUserMedia`) and GPS (`geolocation`).

For remote phone testing over a local server, use:

```bash
cloudflared tunnel --url http://localhost:7860
```

Alternatively, deploy using the included Dockerfile to Hugging Face Spaces (Docker SDK) or Render.

### Docker Deployment

The included Dockerfile installs CPU PyTorch and dependencies and launches the application on port 7860.

```bash
docker build -t pothole-detector .
docker run -p 7860:7860 pothole-detector
```

---

## API Reference (`POST /predict`)

### Form Fields

| Field | Description |
|---|---|
| `image` | Road image (`.jpg` or `.png`), required |
| `lat`, `lon` | Optional GPS coordinates |
| `latitude`, `longitude` | Alternative GPS coordinate names |
| `report` | Boolean, default `false`; persists a new report if not duplicate |
| `draw` | Boolean, default `true`; includes annotated mask image |
| `imgsz` | Inference resolution; 320 for live stream and 640 for photo upload by default |

### Example Request

```bash
curl -X POST http://localhost:7860/predict \
  -F "image=@road.jpg" \
  -F "lat=21.1458" \
  -F "lon=79.0882"
```

---

## Datasets & Preparation

### Datasets Used & Licenses

| Dataset | Class | Size | License | Purpose |
|---|---|---:|---|---|
| Potholes Detection Segmentation (Roboflow) | `pothole` (0) | 780 images | CC BY 4.0 | Street-level pothole images with polygon masks |
| keremberke/pothole-segmentation | `pothole` (0) | 90 images | CC BY 4.0 | Additional lighting and road-surface variations |
| DeepCrack | `crack` (1) | 537 images | Non-commercial research & education only | Pixel-level crack masks across asphalt and concrete |

### Dataset Preparation

The datasets were combined using `training/prepare_data.py`.

```bash
python training/prepare_data.py --coco raw/pothole --masks raw/deepcrack --out dataset
python training/train.py
```

1. **Dataset splitting:** 70% training, 20% validation, and 10% testing, with `seed=42`. Splitting was performed before augmentation.
2. **Leakage prevention:** Source images were grouped using `group_key()` to prevent augmented variants or cropped patches from leaking across dataset splits.
3. **Unified YOLO segmentation labels:** COCO polygons were mapped to class 0 (`pothole`). DeepCrack binary masks were thresholded, dilated, and converted into polygons for class 1 (`crack`).

---

## Model Training & Results

### Training Configuration

- **Architecture:** YOLOv8s-seg
- **Initial Weights:** COCO-pretrained `yolov8s-seg.pt`
- **Training Platform:** Google Colab
- **GPU:** NVIDIA T4
- **Epochs:** 80
- **Image Size:** 640
- **Batch Size:** 16
- **Early Stopping Patience:** 20

### Data Augmentation

- Horizontal flip (`fliplr=0.5`)
- Mosaic augmentation (`1.0`, disabled during the last 10 epochs)
- Scale augmentation (`0.5`)
- Brightness and HSV augmentation (`hsv_v=0.4`)
- Random brightness and contrast (`p=0.3`)
- Motion blur (`blur_limit=7`, `p=0.2`)

### Held-Out Test Set Metrics (Per Class)

| Class | Mask mAP@50 | Mask mAP@50-95 |
|---|---:|---:|
| **Pothole** | **75.7%** | **40.7%** |
| **Crack** | **56.6%** | **27.5%** |

Crack segmentation has lower strict-IoU performance because thin, elongated structures are sensitive to small boundary offsets.

### Training Artifacts

The repository includes:

- `best.pt` — Best trained segmentation model.
- `results.png` — Training and validation curves.
- `confusion_matrix.png` — Confusion matrix.
- `val_predictions.jpg` — Validation predictions.
- `training_report.md` — Training methodology, results, and observations.
- `pothole_detection.ipynb` — Training notebook.

---

## Severity & Duplicate Suppression Logic

### Severity Classification

Severity is estimated using normalized segmentation mask area relative to the frame:

| Mask Area | Severity |
|---|---|
| Less than 2% | Minor |
| 2%–8% | Moderate |
| 8% or more | Severe |

### Duplicate Report Prevention

A three-layer mechanism is implemented:

1. **Consecutive Frame Confirmation:** Requires detection of the same damage class in two consecutive frames before flagging a report.
2. **Temporal Cooldown:** Suppresses repeat reports of the same class within 5 seconds (`COOLDOWN_S=5`).
3. **Spatial-Temporal Geofence:** Suppresses reports of the same class within 8 metres of an existing report during the previous 10 minutes (`RADIUS_M=8`, `WINDOW_S=600`).

---

## Live Speed

- **Local / Tunnel Performance:** Approximately 4.6–6.0 FPS at 320px input using OpenVINO and client-side canvas mask rendering (`draw=false`), as observed during testing.
- **Congested Mobile Networks:** Approximately 2–4,5 FPS.
- **Deployed Render Performance:** May be slower because of free-tier server resource limitations. Local/tunnel FPS should not be interpreted as deployed-server FPS.

---

## Real Road Test

Road testing was performed using the deployed camera scanner. The camera feed and dashboard were demonstrated side by side in the demo video.

### Preliminary Road Test

- **Testing Status:** Preliminary road testing completed.
- **Walk Duration:** Approximately 4 minutes 12 seconds.
- **Distance Walked:** Not recorded by the GPS distance tracker.
- **Camera Detection:** Tested during the road walk.
- **Dashboard:** Demonstrated alongside the live camera scanner.

### Preliminary Detection Results

- **Actual Damage Passed:** 2
- **System Found:** 4–6 detections, including duplicate detections before the cooldown fix.
- **Missed:** 2
- **Wrong Alerts:** Not measured.

### Demo Video

[Watch the Camera and Dashboard Demo](https://drive.google.com/file/d/1KKEnpoGz18O1AO6h1J_HpwtJKJ5KARhK/view?usp=sharing)

**Testing Limitation:** A continuous 500 m road test has not yet been verified. The walked distance was not recorded by the GPS tracker, so no exact distance is claimed.

---

## Project Structure

```text
pothole-detection/
│
├── app.py
├── best.pt
├── requirements.txt
├── Dockerfile
├── README.md
│
├── training/
│   ├── prepare_data.py
│   ├── train.py
│   └── training_report.md
│
├── results.png
├── confusion_matrix.png
├── val_predictions.jpg
│
├── pothole_detection.ipynb
│
└── templates/
    └── camera.html
```

*Note: The structure above highlights the main project files. Refer to the repository for the complete directory structure.*

---

## Future Improvements

- Improve GPS distance tracking reliability.
- Complete and document a continuous 500 m or longer road evaluation.
- Improve crack segmentation performance.
- Optimize inference speed for low-resource mobile devices.
- Explore ONNX and TensorFlow Lite deployment.
- Expand the dataset with more real-world road conditions.
- Improve offline synchronization and mobile performance.

---

## Technologies Used

- Python
- YOLOv8 Instance Segmentation
- PyTorch
- OpenCV
- FastAPI
- HTML, CSS, JavaScript
- Leaflet.js
- IndexedDB
- Server-Sent Events (SSE)
- Google Colab (NVIDIA T4 GPU)
- Docker
- OpenVINO

---

## Author

**Tanushrii Patil**

GitHub: https://github.com/tanushriipatil3

**Project:** Real-Time Pothole & Crack Detection System
