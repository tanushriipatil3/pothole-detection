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

## To fill in
Datasets and licences, test mAP per class, FPS, road test (passed / found / missed / wrong), live link, demo video.
