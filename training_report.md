# Training Report — Real-Time Pothole & Crack Segmentation

## 1. Model Architecture & Initialization
- **Model:** `YOLOv8s-seg` (Ultralytics `8.4.243` `SegmentationModel`, ~11.8M parameters, `best.pt` 22.8 MB)
- **Task:** Instance segmentation (pixel-level polygons/masks, not bounding-box-only)
- **Classes (`nc=2`):** `0: pothole`, `1: crack`
- **Initialization:** COCO-pretrained weights (`yolov8s-seg.pt`), fine-tuned rather than trained from scratch to preserve low-level edge, texture, and shape representations on limited road-damage data.
- **Why `YOLOv8s-seg`:** Offers a strong accuracy-to-latency tradeoff compared to heavier two-stage or transformer segmentation models (`Mask R-CNN`, `SegFormer`, `DeepLabV3`), while capturing thin cracks better than `YOLOv8n-seg` and still exporting cleanly to OpenVINO/ONNX for real-time CPU or edge inference.

## 2. Datasets & Combination Strategy
Three datasets were combined into a unified 2-class YOLO-seg format (`0=pothole`, `1=crack`) via `training/prepare_data.py`:

| Dataset | Class Mapped | Size | Format | License |
|---|---|---|---|---|
| **Potholes Detection Segmentation (Roboflow)** | `pothole` (`0`) | 780 images | COCO polygons | CC BY 4.0 |
| **keremberke/pothole-segmentation (Hugging Face)** | `pothole` (`0`) | 90 images | COCO polygons | CC BY 4.0 |
| **DeepCrack** | `crack` (`1`) | 537 images | Binary pixel masks | Non-commercial research & education only |

### How & Why They Were Combined
1. **Complementary coverage:** Roboflow + `keremberke/pothole-segmentation` provide diverse road-perspective pothole photos, while `DeepCrack` provides dense pixel-accurate road crack masks across varied asphalt and concrete textures.
2. **Preventing data leakage (`70 / 20 / 10` group-aware split):** Each source is split **before** any augmentation or copying (`70% train`, `20% val`, `10% test`, `seed=42`). `group_key()` strips Roboflow `.rf.` augmentation suffixes and groups cropped patches by photo stem so variants of the same physical photo never leak across train/val/test splits.
3. **Mask-to-polygon conversion (`DeepCrack`):** Binary masks (`> 127`) are lightly dilated with a `3x3` kernel before `cv2.findContours` (`contourArea > 50`) so ultra-thin 1–2 px crack segments do not break into fragmented tiny contours below the area filter.
4. **Known DeepCrack labelling quirk:** Some DeepCrack concrete/spalling samples contain wide eroded patches or textured boundaries that resemble shallow potholes (visible in `val_predictions.jpg`), and thin hairline background texture can trigger false positives at low confidence thresholds. This is documented and mitigated at inference time with `conf=0.35` and 2-frame consecutive confirmation.

## 3. Training Environment & Hyperparameters
- **Training Environment:** Google Colab GPU (outputs saved to `/content/drive/MyDrive/pothole_runs`)
- **Input Size:** `640x640` (`imgsz=640`)
- **Batch Size:** `16`
- **Seed:** `42`
- **Epochs:** `80` planned, `patience=20`
- **Why training stopped:** Training ran for the full **80 epochs** (`results.png` shows box, seg, cls, and dfl losses decreasing steadily and mask mAP@50 climbing through epoch 80 without plateauing for 20 epochs, so early stopping did not trigger early).

## 4. Data Augmentations Used & Rationale
| Augmentation | Setting | Why Used |
|---|---|---|
| Horizontal flip | `fliplr=0.5` | Road damage has no left/right orientation bias |
| Mosaic | `mosaic=1.0`, `close_mosaic=10` | Exposes model to multiple scales and partial views; disabled in last 10 epochs for clean boundary refinement |
| Scale variation | `scale=0.5` | Handles potholes/cracks both close to the camera and several metres ahead |
| Brightness / HSV value | `hsv_v=0.4`, `RandomBrightnessContrast(p=0.3)` | Simulates harsh sunlight, tree shadows, and overcast conditions |
| Motion blur | `Albumentations MotionBlur(blur_limit=7, p=0.2)` | Models hand-held camera shake while walking along a road |

## 5. Evaluation Results

### Validation Set (`best.pt` checkpoint metrics)
- **Mask Precision:** `74.5%` (`0.7450`)
- **Mask Recall:** `63.3%` (`0.6332`)
- **Mask mAP@50:** `67.8%` (`0.6781`)
- **Mask mAP@50-95:** `35.7%` (`0.3574`)
- **Box mAP@50 / mAP@50-95:** `68.2%` / `43.7%`

### Held-Out Test Set (Per-Class Results)
| Class | Mask mAP@50 | Mask mAP@50-95 | Target (>= 50% mAP@50) |
|---|---|---|---|
| **pothole** | **75.7%** | **40.7%** | Exceeds 65% strong target |
| **crack** | **56.6%** | **27.5%** | Meets >= 50% target |

### Per-Class Analysis & Confusion Matrix Insights
- **Why `pothole` scores higher (75.7% vs 56.6% mAP@50):** Potholes are compact, high-contrast concave regions with clear boundaries, yielding strong IoU overlap even at strict thresholds (`40.7%` mAP@50-95).
- **Why `crack` is harder (56.6% mAP@50, 27.5% mAP@50-95):** Cracks are thin, elongated, branching structures only a few pixels wide. A 2–3 pixel shift in the predicted mask drastically lowers mask IoU, pulling down `mAP@50-95` even when the crack is visually well-traced (`val_predictions.jpg`).
- **Confusion matrix (`confusion_matrix.png`):** On the validation set, true detections are `310` potholes (49 missed, 4 confused with crack) and `292` cracks (28 missed, 0 confused with pothole). Ultralytics plots the confusion matrix at low confidence (`conf=0.25`), producing background false positives (`1846` pothole, `5251` crack) on road textures/shadows; raising deployment confidence to `0.35` and requiring 2 consecutive frames in live camera mode filters these out.

## 6. Inference Speed (FPS)
- **Local / Tunnel CPU Setup (OpenVINO, `imgsz=320`):** `4.6 – 6.0 FPS` typical over local/tunnel connection (`2 – 3 FPS` under high network latency).
- **Live App Optimizations:** Live camera frames default to `imgsz=320` and `draw=false` (lightweight JSON polygon return drawn client-side on `<canvas>`), while static high-res photo uploads default to `imgsz=640` for maximum mask detail.

## 7. Submitted Training Artifacts
- `results.png` — Training and validation loss & mAP curves across all 80 epochs
- `confusion_matrix.png` — Validation set per-class confusion matrix
- `val_predictions.jpg` — 3x3 grid of held-out test set predictions with segmentation masks
- `best.pt` — Trained `YOLOv8s-seg` checkpoint weights
- `training_report.md` — This report
