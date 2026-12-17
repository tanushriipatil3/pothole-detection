# Pothole and crack detection

## Train (Colab or Kaggle, GPU)
    pip install -r requirements.txt
    # pothole: keremberke/pothole-segmentation, unzip data/*.zip into raw/pothole
    # cracks: github.com/yhlleo/DeepCrack, unzip dataset/DeepCrack.zip into raw/deepcrack
    python training/prepare_data.py --coco raw/pothole --masks raw/deepcrack
    python training/train.py
Copy `runs/pothole/weights/best.pt` to the repo root.

## Run
    uvicorn app:app --host 0.0.0.0 --port 7860
Dashboard `/`, phone camera `/camera` (needs HTTPS), API `POST /predict`.

## Logic
- Reports need detections in two consecutive frames and GPS accuracy under 20 m.
- Duplicate: same type within 8 m in the last 10 minutes.
- Severity by mask share of frame: under 2% minor, under 8% moderate, else severe.
## Datasets
- Potholes Detection Segmentation (Roboflow), 780 images, CC BY 4.0
- keremberke/pothole-segmentation, 90 images, CC BY 4.0
- DeepCrack, 537 images, non-commercial research and education only

Pothole sets give mask labels for potholes; DeepCrack adds the crack class.

## Results (test set)
| Class | Mask mAP@50 | Mask mAP@50-95 |
|---|---|---|
| pothole | 75.7% | 40.7% |
| crack | 56.6% | 27.5% |

See training_report.md, including a known DeepCrack labelling issue.

## Live speed
FILL FPS. OpenVINO, 320 px input, laptop CPU through Cloudflare Tunnel.

To create the OpenVINO model:

    pip install openvino
    yolo export model=best.pt format=openvino dynamic=True
    set MODEL=best_openvino_model

## Real road test
FILL: distance, passed, found, missed, false alerts

## Links
- Live link: FILL (works only while the host laptop is on)
- Demo video: - https://drive.google.com/file/d/1KKEnpoGz18O1AO6h1J_HpwtJKJ5KARhK/view?usp=sharing
