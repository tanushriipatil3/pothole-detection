"""Build a YOLO-seg dataset (0=pothole, 1=crack). Split 70/20/10 BEFORE augmentation.
Usage: python prepare_data.py --coco raw/pothole --masks raw/deepcrack raw/crack500"""
import argparse, json, random, re, shutil
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np

IMG = {".jpg", ".jpeg", ".png"}

def group_key(src, stem):
    stem = stem.split(".rf.")[0]                  # Roboflow copies of one photo
    m = re.match(r"(\d{8}_\d{6})", stem)          # CRACK500 crops of one photo
    return f"{src}:{m.group(1) if m else stem}"

def line(cls, pts, w, h):
    p = np.array(pts, float).reshape(-1, 2) / [w, h]
    return f"{cls} " + " ".join(f"{v:.6f}" for v in p.clip(0, 1).ravel())

def from_coco(root):
    for ann in Path(root).rglob("*.json"):
        d = json.loads(ann.read_text())
        if "annotations" not in d: continue
        cat_map = {}
        for c in d.get("categories", []):
            cname = str(c.get("name", "")).lower()
            if "crack" in cname:
                cat_map[c["id"]] = 1
            elif "pothole" in cname or not cat_map:
                cat_map[c["id"]] = 0
        by_img = defaultdict(list)
        for a in d["annotations"]:
            cls_id = cat_map.get(a.get("category_id"), 0) if cat_map else 0
            if cls_id is None: continue
            if isinstance(a["segmentation"], list):
                for seg in a["segmentation"]:
                    by_img[a["image_id"]].append((cls_id, seg))
        for im in d["images"]:
            f = ann.parent / im["file_name"]
            labels = [line(cls_id, s, im["width"], im["height"]) for cls_id, s in by_img[im["id"]] if len(s) >= 6]
            if f.exists(): yield group_key(root, f.stem), f, labels

def from_masks(root):
    files = [f for f in Path(root).rglob("*") if f.suffix.lower() in IMG]
    is_mask = lambda f: any(k in str(f.parent).lower() for k in ("lab", "mask", "gt"))
    masks = {f.stem.replace("_mask", ""): f for f in files if is_mask(f) or f.stem.endswith("_mask")}
    for f in files:
        m = masks.get(f.stem)
        if not m or m == f: continue
        g = cv2.imread(str(m), 0)
        if g is None: continue
        h, w = g.shape
        b = cv2.dilate((g > 127).astype(np.uint8), np.ones((3, 3), np.uint8))  # keep thin cracks
        cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        labels = [line(1, c, w, h) for c in cs if len(c) >= 3 and cv2.contourArea(c) > 50]
        yield group_key(root, f.stem), f, labels

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", nargs="*", default=[])
    ap.add_argument("--masks", nargs="*", default=[])
    ap.add_argument("--out", default="dataset")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    for src, fn in [(s, from_coco) for s in a.coco] + [(s, from_masks) for s in a.masks]:
        groups = defaultdict(list)
        for key, f, labels in fn(src): groups[key].append((f, labels))
        keys = sorted(groups); random.Random(42).shuffle(keys)
        n = len(keys); counts = defaultdict(int)
        for i, k in enumerate(keys):              # split each source separately
            split = "train" if i < .7 * n else "val" if i < .9 * n else "test"
            for f, labels in groups[k]:
                name = f"{Path(src).name}_{counts[split]}"; counts[split] += 1
                for sub in ("images", "labels"): (out / sub / split).mkdir(parents=True, exist_ok=True)
                shutil.copy(f, out / "images" / split / (name + f.suffix.lower()))
                (out / "labels" / split / (name + ".txt")).write_text("\n".join(labels))
        print(src, dict(counts))
        assert counts, f"No images found in {src}"
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [pothole, crack]\n")
