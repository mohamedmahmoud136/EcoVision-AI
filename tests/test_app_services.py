import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from app.core import model_manager as model_manager_module
from app.core.model_manager import ModelManager
from app.services.analytics_service import AnalyticsService
from app.services.classification_service import ClassificationService
from app.services.model_comparison_service import ModelComparisonService
from app.services.video_service import VideoService


class _FakeClassifier:
    architecture = "resnet50"
    class_names = ["battery", "plastic"]
    device = "cpu"

    def __init__(self, path, device):
        self.path = path
        self.device = device

    def predict_one(self, path, top_k=3):
        return {"status": "ok", "predicted_class": "battery", "confidence": 0.9,
                "top_k": [{"class_name": "battery", "confidence": 0.9}],
                "inference_ms_per_image": 1.0}

    def predict_many(self, paths, top_k=3, batch_size=16):
        return [self.predict_one(path, top_k) for path in paths]


def test_model_manager_discovers_lazily_caches_and_reports_missing(tmp_path, monkeypatch):
    checkpoint = tmp_path / "demo_best.pt"
    checkpoint.touch()
    count = []
    monkeypatch.setattr(model_manager_module, "WasteClassifier", lambda path, device: count.append(1) or _FakeClassifier(path, device))
    manager = ModelManager({"Demo": checkpoint, "Missing": tmp_path / "missing.pt"}, device="cpu")

    assert manager.available_models() == ["Demo"]
    assert manager.status() == {"Demo": "available", "Missing": "missing"}
    assert len(count) == 0
    assert manager.get("Demo") is manager.get("Demo")
    assert len(count) == 1


def test_classification_service_and_analytics_storage(tmp_path, monkeypatch):
    checkpoint = tmp_path / "resnet50_best.pt"
    checkpoint.touch()
    monkeypatch.setattr(model_manager_module, "WasteClassifier", lambda path, device: _FakeClassifier(path, device))
    service = ClassificationService(ModelManager({"ResNet50": checkpoint}, device="cpu"))
    image = tmp_path / "sample.png"
    Image.new("RGB", (24, 30)).save(image)
    result = service.predict_image(image)
    assert result["predicted_class"] == "battery"
    assert service.predict_top_k(image)[0]["class_name"] == "battery"

    class Upload:
        name = "upload.png"
        def getvalue(self):
            return image.read_bytes()

    progress = []
    batch = service.predict_uploads([Upload()], progress=lambda done, total: progress.append((done, total)))
    assert batch[0]["filename"] == "upload.png" and batch[0]["status"] == "ok"
    assert progress == [(1, 1)]

    analytics = AnalyticsService(tmp_path / "analytics.sqlite")
    assert analytics.records().empty
    analytics.record("ResNet50", "image", result)
    rows = analytics.records()
    assert len(rows) == 1 and rows.iloc[0].predicted_class == "battery"
    analytics.clear()
    assert analytics.records().empty


def test_model_comparison_loader_reads_saved_summary(tmp_path):
    folder = tmp_path / "comparison"
    folder.mkdir()
    (folder / "comparison_summary.json").write_text(json.dumps({"best_by_macro_f1": "resnet50"}))
    pd.DataFrame([{"model": "resnet50", "accuracy": 0.97}]).to_csv(folder / "model_comparison.csv", index=False)
    comparison = ModelComparisonService(tmp_path)
    assert comparison.summary()["best_by_macro_f1"] == "resnet50"
    assert comparison.metrics().iloc[0]["accuracy"] == 0.97


def test_video_service_upload_integration(tmp_path):
    source = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (24, 24))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(np.zeros((24, 24, 3), dtype=np.uint8))
    writer.release()

    class Upload:
        name = "tiny.avi"
        def getvalue(self):
            return source.read_bytes()

    class Manager:
        def get(self, name):
            return _FakeClassifier(None, "cpu")

    rows, frame, video_path, csv_path, folder = VideoService(Manager()).classify(Upload(), "ResNet50", 0.5)
    try:
        assert len(rows) == 2 and frame.iloc[0].model == "resnet50"
        assert video_path.is_file() and csv_path.is_file()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
