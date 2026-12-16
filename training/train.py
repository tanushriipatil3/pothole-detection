import random
from pathlib import Path
import albumentations as A, cv2, numpy as np
from ultralytics import YOLO

RUNS = "/content/drive/MyDrive/pothole_runs"
aug = [A.MotionBlur(blur_limit=7, p=0.2), A.RandomBrightnessContrast(p=0.3)]
last = Path(RUNS) / "pothole/weights/last.pt"
if last.exists():
    YOLO(last).train(resume=True, augmentations=aug)
else:
    YOLO("yolov8s-seg.pt").train(data="dataset/data.yaml", epochs=80, patience=20, imgsz=640,
        batch=16, seed=42, fliplr=0.5, mosaic=1.0, close_mosaic=10, hsv_v=0.4, scale=0.5,
        augmentations=aug, project=RUNS, name="pothole", exist_ok=True)

best = YOLO(f"{RUNS}/pothole/weights/best.pt")
m = best.val(data="dataset/data.yaml", split="test", project=RUNS, name="test", exist_ok=True)
for i, c in enumerate(m.seg.ap_class_index):
    print(f"TEST {best.names[c]}: mask mAP50={m.seg.ap50[i]:.3f} mAP50-95={m.seg.ap[i]:.3f}")
imgs = random.Random(1).sample(sorted(Path("dataset/images/test").glob("*")), 9)
tiles = [cv2.resize(r.plot(), (480, 480)) for r in best(imgs)]
cv2.imwrite(f"{RUNS}/val_predictions.jpg", np.vstack([np.hstack(tiles[i:i+3]) for i in (0, 3, 6)]))
