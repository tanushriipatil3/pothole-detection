from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import sqlite3
import threading
import time
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

DEFAULT_MODEL = "best_openvino_model" if os.path.isdir("best_openvino_model") else "best.pt"
MODEL_PATH = os.getenv("MODEL", DEFAULT_MODEL)
CONF_THRESH = float(os.getenv("CONF", "0.35"))
LIVE_IMGSZ = int(os.getenv("LIVE_IMGSZ", "320"))
UPLOAD_IMGSZ = int(os.getenv("UPLOAD_IMGSZ", "640"))
RADIUS_M = float(os.getenv("DEDUP_RADIUS_M", "8"))
WINDOW_S = float(os.getenv("DEDUP_WINDOW_S", "600"))
COOLDOWN_S = float(os.getenv("DEDUP_COOLDOWN_S", "5"))

model = YOLO(MODEL_PATH)
lock = threading.Lock()
os.makedirs("data/photos", exist_ok=True)

db = sqlite3.connect("data/reports.db", check_same_thread=False)
db.row_factory = sqlite3.Row
db.execute("PRAGMA journal_mode=WAL")
db.execute(
    "CREATE TABLE IF NOT EXISTS reports("
    "id TEXT PRIMARY KEY, type TEXT, severity TEXT, conf REAL, "
    "lat REAL, lon REAL, ts REAL, area_pct REAL DEFAULT 0)"
)
# Migrate older DBs if area_pct column does not exist yet
cols = {row["name"] for row in db.execute("PRAGMA table_info(reports)").fetchall()}
if "area_pct" not in cols:
    db.execute("ALTER TABLE reports ADD COLUMN area_pct REAL DEFAULT 0")
db.commit()

app = FastAPI(title="Road Damage Detection API", version="2.0.0")
app.mount("/photos", StaticFiles(directory="data/photos"), name="photos")

_subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
_sub_lock = threading.Lock()


def _load_cascades() -> list:
    """Load built-in OpenCV Haar cascades for face and license plate privacy blur."""
    clf_cls = getattr(cv2, "CascadeClassifier", None)
    cv_data = getattr(cv2, "data", None)
    cascade_dir = getattr(cv_data, "haarcascades", "") if cv_data is not None else ""
    if clf_cls is None or not cascade_dir:
        return []
    names = (
        "haarcascade_frontalface_default.xml",
        "haarcascade_profileface.xml",
        "haarcascade_russian_plate_number.xml",
    )
    loaded = []
    for name in names:
        path = os.path.join(cascade_dir, name)
        if os.path.isfile(path):
            clf = clf_cls(path)
            if not clf.empty():
                loaded.append(clf)
    return loaded


_CASCADES = _load_cascades()


def blur_privacy_regions(img: np.ndarray) -> np.ndarray:
    """Blur detected faces and vehicle license plates in saved report images."""
    if not _CASCADES:
        return img
    out = img.copy()
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    for clf in _CASCADES:
        boxes = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))
        for x, y, bw, bh in boxes:
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if x2 <= x1 or y2 <= y1:
                continue
            k = max(23, (min(bw, bh) // 2) | 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out


def metres(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Approximate ground distance in metres between two WGS84 coordinates."""
    return 111320.0 * math.hypot(lat2 - lat1, (lon2 - lon1) * math.cos(math.radians(lat1)))


def severity(area: float) -> str:
    """Classify damage severity by normalized mask share of the frame."""
    return "minor" if area < 0.02 else "moderate" if area < 0.08 else "severe"


def _is_duplicate(damage_type: str, lat: float, lon: float, now: float) -> bool:
    """Suppress duplicates using both short temporal cooldown and spatial-temporal radius."""
    recent = db.execute(
        "SELECT lat, lon, ts FROM reports WHERE type=? AND ts>?",
        (damage_type, now - WINDOW_S),
    ).fetchall()
    for row in recent:
        if abs(now - row["ts"]) < COOLDOWN_S:
            return True
        if metres(lat, lon, row["lat"], row["lon"]) < RADIUS_M:
            return True
    return False


def _notify_subscribers(record: dict) -> None:
    """Push newly saved reports to connected SSE dashboard clients."""
    with _sub_lock:
        targets = list(_subscribers)
    for loop, queue in targets:
        loop.call_soon_threadsafe(queue.put_nowait, record)


def _extract_detections(result) -> list[dict]:
    """Extract normalized segmentation polygons, confidence, and severity from YOLO output."""
    dets = []
    if result.masks is None:
        return dets
    for poly, box in zip(result.masks.xyn, result.boxes):
        if len(poly) < 3:
            continue
        area = float(cv2.contourArea(poly.astype(np.float32)))
        dets.append(
            {
                "type": model.names[int(box.cls)],
                "confidence": round(float(box.conf), 3),
                "severity": severity(area),
                "area_pct": round(area * 100.0, 2),
                "polygon": poly.round(4).tolist(),
            }
        )
    return dets


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_PATH,
        "classes": model.names,
        "dedup_radius_m": RADIUS_M,
        "dedup_cooldown_s": COOLDOWN_S,
        "dedup_window_s": WINDOW_S,
    }


@app.post("/predict")
def predict(
    image: UploadFile = File(...),
    lat: float | None = Form(None),
    lon: float | None = Form(None),
    latitude: float | None = Form(None),
    longitude: float | None = Form(None),
    report: bool = Form(False),
    report_types: str | None = Form(None),
    draw: bool = Form(True),
    imgsz: int | None = Form(None),
    ts: float | None = Form(None),
):
    raw_bytes = image.file.read()
    img = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Not a readable image")

    eff_lat = lat if lat is not None else latitude
    eff_lon = lon if lon is not None else longitude
    eff_imgsz = max(160, min(1280, imgsz)) if imgsz is not None else (UPLOAD_IMGSZ if draw else LIVE_IMGSZ)

    t0 = time.perf_counter()
    with lock:
        result = model(img, conf=CONF_THRESH, imgsz=eff_imgsz, verbose=False)[0]
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    dets = _extract_detections(result)
    out: dict = {
        "detections": dets,
        "count": len(dets),
        "reported": [],
        "inference_ms": inference_ms,
    }
    if eff_lat is not None and eff_lon is not None:
        out["lat"] = eff_lat
        out["lon"] = eff_lon

    allowed_types = (
        {t.strip() for t in report_types.split(",") if t.strip()}
        if report_types is not None
        else None
    )

    should_save = report and eff_lat is not None and eff_lon is not None and bool(dets)
    plot = result.plot() if (draw or should_save) else None

    if should_save and plot is not None:
        now = ts if ts is not None else time.time()
        safe_plot = blur_privacy_regions(plot)
        new_records = []
        with lock:
            for det in dets:
                if allowed_types is not None and det["type"] not in allowed_types:
                    continue
                if _is_duplicate(det["type"], eff_lat, eff_lon, now):
                    continue
                rid = uuid.uuid4().hex
                cv2.imwrite(f"data/photos/{rid}.jpg", safe_plot)
                db.execute(
                    "INSERT INTO reports(id, type, severity, conf, lat, lon, ts, area_pct) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (rid, det["type"], det["severity"], det["confidence"], eff_lat, eff_lon, now, det["area_pct"]),
                )
                out["reported"].append(det["type"])
                new_records.append(
                    {
                        "id": rid,
                        "type": det["type"],
                        "severity": det["severity"],
                        "conf": det["confidence"],
                        "lat": eff_lat,
                        "lon": eff_lon,
                        "ts": now,
                        "area_pct": det["area_pct"],
                    }
                )
            db.commit()
        for rec in new_records:
            _notify_subscribers(rec)

    if draw and plot is not None:
        ok, buf = cv2.imencode(".jpg", plot, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            out["image"] = base64.b64encode(buf).decode()
    return out


@app.get("/reports")
def reports(damage_type: str | None = None, severity_level: str | None = None):
    clauses, params = [], []
    if damage_type:
        clauses.append("type=?")
        params.append(damage_type)
    if severity_level:
        clauses.append("severity=?")
        params.append(severity_level)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with lock:
        rows = db.execute(f"SELECT * FROM reports {where} ORDER BY ts", params).fetchall()
        return [dict(row) for row in rows]


@app.delete("/reports/{rid}")
def delete_report(rid: str):
    with lock:
        cur = db.execute("DELETE FROM reports WHERE id=?", (rid,))
        db.commit()
    if cur.rowcount == 0:
        raise HTTPException(404, "Report not found")
    photo_path = f"data/photos/{rid}.jpg"
    if os.path.isfile(photo_path):
        os.remove(photo_path)
    return {"deleted": rid}


@app.delete("/reports")
def clear_reports():
    with lock:
        ids = [r["id"] for r in db.execute("SELECT id FROM reports").fetchall()]
        db.execute("DELETE FROM reports")
        db.commit()
    for rid in ids:
        photo_path = f"data/photos/{rid}.jpg"
        if os.path.isfile(photo_path):
            os.remove(photo_path)
    return {"cleared": len(ids)}


@app.get("/events")
async def events():
    """Server-Sent Events stream for instant dashboard pin updates."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    with _sub_lock:
        _subscribers.append((loop, queue))

    async def stream():
        try:
            yield "event: ping\ndata: ok\n\n"
            while True:
                try:
                    rec = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield f"event: report\ndata: {json.dumps(rec)}\n\n"
                except asyncio.TimeoutError:
                    yield "event: ping\ndata: keepalive\n\n"
        finally:
            with _sub_lock:
                if (loop, queue) in _subscribers:
                    _subscribers.remove((loop, queue))

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.get("/")
def dashboard():
    return FileResponse("static/dashboard.html")


@app.get("/camera")
def camera():
    return FileResponse("static/camera.html")
