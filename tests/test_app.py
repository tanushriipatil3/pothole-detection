import importlib
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
from fastapi import UploadFile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _ensure_stub_deps():
    """Provide lightweight stubs only if cv2/ultralytics/multipart are absent in the test env."""
    if "cv2" not in sys.modules:
        try:
            import cv2  # noqa: F401
        except ImportError:
            cv2_stub = types.ModuleType("cv2")
            cv2_stub.IMREAD_COLOR = 1
            cv2_stub.IMWRITE_JPEG_QUALITY = 1
            cv2_stub.data = types.SimpleNamespace(haarcascades="")
            cv2_stub.imdecode = lambda buf, flag: np.zeros((100, 100, 3), dtype=np.uint8) if len(buf) > 4 else None
            cv2_stub.imencode = lambda ext, img, params=None: (True, np.frombuffer(b"fakejpg", dtype=np.uint8))
            cv2_stub.imwrite = lambda path, img: Path(path).write_bytes(b"fakejpg") or True
            cv2_stub.cvtColor = lambda img, code: img[:, :, 0]
            cv2_stub.COLOR_BGR2GRAY = 6
            cv2_stub.GaussianBlur = lambda img, k, s: img
            cv2_stub.contourArea = lambda pts: float(
                0.5 * abs(
                    np.dot(pts[:, 0], np.roll(pts[:, 1], 1))
                    - np.dot(pts[:, 1], np.roll(pts[:, 0], 1))
                )
            )
            sys.modules["cv2"] = cv2_stub

    if "ultralytics" not in sys.modules:
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            ul_stub = types.ModuleType("ultralytics")

            class _FakeBox:
                def __init__(self, cls_id, conf):
                    self.cls = cls_id
                    self.conf = conf

            class _FakeResult:
                def __init__(self):
                    poly = np.array([[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]], dtype=np.float32)
                    self.masks = types.SimpleNamespace(xyn=[poly])
                    self.boxes = [_FakeBox(0, 0.88)]

                def plot(self):
                    return np.zeros((100, 100, 3), dtype=np.uint8)

            class _FakeYOLO:
                def __init__(self, *args, **kwargs):
                    self.names = {0: "pothole", 1: "crack"}

                def __call__(self, *args, **kwargs):
                    return [_FakeResult()]

            ul_stub.YOLO = _FakeYOLO
            sys.modules["ultralytics"] = ul_stub

    # Allow importing app.py even when python-multipart is absent in a minimal test env
    try:
        import python_multipart  # noqa: F401
    except ImportError:
        try:
            import multipart  # noqa: F401
        except ImportError:
            mp = types.ModuleType("python_multipart")
            mp.__version__ = "0.0.20"
            sys.modules["python_multipart"] = mp
            sys.modules["multipart"] = mp


class AppApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_stub_deps()
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.old_cwd = os.getcwd()
        os.chdir(cls.tmp.name)
        os.makedirs("static", exist_ok=True)
        for page in ("camera.html", "dashboard.html"):
            (Path("static") / page).write_text((ROOT / "static" / page).read_text(encoding="utf-8"), encoding="utf-8")
        cls.app_mod = importlib.import_module("app")

    @classmethod
    def tearDownClass(cls):
        cls.app_mod.db.close()
        os.chdir(cls.old_cwd)
        cls.tmp.cleanup()

    def setUp(self):
        self.app_mod.clear_reports()

    def test_health_and_static_files(self):
        h = self.app_mod.health()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(self.app_mod.dashboard().path, "static/dashboard.html")
        self.assertEqual(self.app_mod.camera().path, "static/camera.html")

    def test_severity_and_distance_helpers(self):
        self.assertEqual(self.app_mod.severity(0.01), "minor")
        self.assertEqual(self.app_mod.severity(0.05), "moderate")
        self.assertEqual(self.app_mod.severity(0.10), "severe")
        self.assertLess(self.app_mod.metres(21.1458, 79.0882, 21.1458, 79.0882), 0.01)
        self.assertGreater(self.app_mod.metres(21.1458, 79.0882, 21.1460, 79.0882), 15.0)

    def test_predict_and_deduplication(self):
        def call_predict(lat, lon, ts, report=True):
            uf = UploadFile(filename="road.jpg", file=io.BytesIO(b"1234567890"))
            return self.app_mod.predict(
                image=uf, lat=lat, lon=lon, latitude=None, longitude=None,
                report=report, report_types=None, draw=True, imgsz=None, ts=ts,
            )

        j1 = call_predict(21.1458, 79.0882, 1000.0)
        self.assertEqual(j1["reported"], ["pothole"])
        self.assertEqual(j1["detections"][0]["severity"], "moderate")
        self.assertIn("image", j1)

        # Within 5s cooldown -> suppressed even if GPS drifted 12m
        j2 = call_predict(21.14592, 79.0882, 1002.0)
        self.assertEqual(j2["reported"], [])

        # Same spot within 8m radius after cooldown -> still suppressed
        j3 = call_predict(21.14582, 79.0882, 1010.0)
        self.assertEqual(j3["reported"], [])

        # After cooldown (ts=1010) and > 8m away -> accepted
        j4 = call_predict(21.1460, 79.0882, 1010.0)
        self.assertEqual(j4["reported"], ["pothole"])

        reps = self.app_mod.reports()
        self.assertEqual(len(reps), 2)
        self.assertTrue(Path(f"data/photos/{reps[0]['id']}.jpg").is_file())

        # Delete single report and verify photo cleanup
        del_res = self.app_mod.delete_report(reps[0]["id"])
        self.assertEqual(del_res["deleted"], reps[0]["id"])
        self.assertFalse(Path(f"data/photos/{reps[0]['id']}.jpg").exists())
        self.assertEqual(len(self.app_mod.reports()), 1)


if __name__ == "__main__":
    unittest.main()
