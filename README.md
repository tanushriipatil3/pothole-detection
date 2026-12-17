# Pothole and crack detection

Live road damage detection with a YOLOv8s-seg model (classes: pothole, crack), GPS reports and a map dashboard.

## Setup
    pip install -r requirements.txt
    yolo export model=best.pt format=openvino dynamic=True
    set MODEL=best_openvino_model
    uvicorn app:app --port 7860
    cloudflared tunnel --url http://localhost:7860

Dashboard `/`, phone camera `/camera`, API `POST /predict`.

## Training
    python training/prepare_data.py --coco raw/pothole --masks raw/deepcrack
    python training/train.py

## Datasets
- Potholes Detection Segmentation (Roboflow), 780 images, CC BY 4.0
- keremberke/pothole-segmentation, 90 images, CC BY 4.0
- DeepCrack, 537 images, non-commercial research and education only

## Results (test set)
| Class | Mask mAP@50 | Mask mAP@50-95 |
|---|---|---|
| pothole | 75.7% | 40.7% |
| crack | 56.6% | 27.5% |

See training_report.md, including a known DeepCrack labelling issue.

## Report logic
- A report needs detections in two consecutive frames and GPS accuracy under 20 m.
- Same type within 8 m in 10 minutes counts as a duplicate.
- Severity by mask share of frame: under 2% minor, under 8% moderate, else severe.

## Live speed
Mostly 4.6-6 FPS, sometimes 2-3 FPS depending on the network. OpenVINO, 320 px input, laptop CPU through Cloudflare Tunnel.

## Field test
- Distance: short, not measured (below the required 500 m)
- Damage present (potholes and cracks): 2
- Found / missed / false alerts: 4-6 / 2/dont know
- Report locations varied with GPS accuracy.

## Links
- Live link: https://waterproof-gasoline-supports-accurate.trycloudflare.com (works only while the host laptop is running)
- Demo video: https://drive.google.com/file/d/1KKEnpoGz18O1AO6h1J_HpwtJKJ5KARhK/view?usp=sharing
