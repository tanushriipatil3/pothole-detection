import base64, math, os, sqlite3, threading, time, uuid
import cv2, numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

model = YOLO(os.getenv("MODEL", "best.pt"))
lock = threading.Lock()
os.makedirs("data/photos", exist_ok=True)
db = sqlite3.connect("data/reports.db", check_same_thread=False)
db.row_factory = sqlite3.Row
db.execute("CREATE TABLE IF NOT EXISTS reports(id TEXT, type TEXT, severity TEXT, conf REAL, lat REAL, lon REAL, ts REAL)")
app = FastAPI()
app.mount("/photos", StaticFiles(directory="data/photos"))
RADIUS_M, WINDOW_S = 8, 600

def metres(a, b, c, d):
    return 111320 * math.hypot(c - a, (d - b) * math.cos(math.radians(a)))

def severity(area):                               # share of the frame covered by the mask
    return "minor" if area < 0.02 else "moderate" if area < 0.08 else "severe"

@app.post("/predict")
def predict(image: UploadFile = File(...), lat: float | None = Form(None), lon: float | None = Form(None),
            report: bool = Form(False), draw: bool = Form(True)):
    img = cv2.imdecode(np.frombuffer(image.file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise HTTPException(400, "Not a readable image")
    with lock:
        r = model(img, conf=0.35, verbose=False)[0]
    dets = []
    if r.masks is not None:
        for poly, box in zip(r.masks.xyn, r.boxes):
            if len(poly) < 3: continue
            area = float(cv2.contourArea(poly.astype(np.float32)))
            dets.append({"type": model.names[int(box.cls)], "confidence": round(float(box.conf), 3),
                         "severity": severity(area), "polygon": poly.round(4).tolist()})
    out = {"detections": dets, "reported": []}
    plot = r.plot() if draw or (report and dets) else None
    if report and lat is not None and lon is not None:
        with lock:
            now = time.time()
            for d in dets:
                near = db.execute("SELECT lat,lon FROM reports WHERE type=? AND ts>?", (d["type"], now - WINDOW_S)).fetchall()
                if any(metres(lat, lon, x["lat"], x["lon"]) < RADIUS_M for x in near): continue
                rid = uuid.uuid4().hex
                cv2.imwrite(f"data/photos/{rid}.jpg", plot)
                db.execute("INSERT INTO reports VALUES(?,?,?,?,?,?,?)",
                           (rid, d["type"], d["severity"], d["confidence"], lat, lon, now))
                out["reported"].append(d["type"])
            db.commit()
    if draw:
        out["image"] = base64.b64encode(cv2.imencode(".jpg", plot)[1]).decode()
    return out

@app.get("/reports")
def reports():
    with lock:
        return [dict(x) for x in db.execute("SELECT * FROM reports ORDER BY ts")]

@app.get("/")
def dashboard(): return FileResponse("static/dashboard.html")

@app.get("/camera")
def camera(): return FileResponse("static/camera.html")
