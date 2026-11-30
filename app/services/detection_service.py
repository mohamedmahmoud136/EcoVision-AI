from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from app.config import DEFAULT_DETECTION_MODEL, IMAGE_EXTENSIONS
from src.detection.inference import detect_video


class DetectionService:
    """Application service for YOLO11 image and video object detection."""

    def __init__(self, manager) -> None:
        self.manager = manager

    def _resolve_model_name(self, model_name: str | None) -> str:
        available = self.manager.available_models()
        if model_name is not None:
            return model_name
        if DEFAULT_DETECTION_MODEL in available:
            return DEFAULT_DETECTION_MODEL
        if available:
            return available[0]
        return DEFAULT_DETECTION_MODEL

    def detect_image(self, image_path: str | Path, model_name: str | None = None, conf: float = 0.25) -> dict[str, Any]:
        selected = self._resolve_model_name(model_name)
        detector = self.manager.get(selected)
        return detector.predict_image(image_path, conf=conf)

    def detect_upload(self, upload, model_name: str | None = None, conf: float = 0.25) -> dict[str, Any]:
        suffix = Path(upload.name).suffix.lower().lstrip(".")
        if suffix not in IMAGE_EXTENSIONS:
            return {
                "status": "error",
                "error": f"Unsupported image extension '.{suffix}'. Supported: {', '.join(IMAGE_EXTENSIONS)}",
                "detections": [],
                "detection_count": 0,
            }
        folder = Path(tempfile.mkdtemp(prefix="smart_waste_det_"))
        target = folder / (Path(upload.name).name or f"upload.{suffix}")
        try:
            target.write_bytes(upload.getvalue())
            return self.detect_image(target, model_name=model_name, conf=conf)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def detect_video(
        self,
        upload,
        model_name: str | None = None,
        interval: float = 1.0,
        conf: float = 0.25,
        analysis_mode: str = "fast",
    ):
        selected = self._resolve_model_name(model_name)
        folder = Path(tempfile.mkdtemp(prefix="smart_waste_det_video_"))
        video = folder / (Path(upload.name).name or "upload.mp4")
        video.write_bytes(upload.getvalue())
        output = folder / "output"
        try:
            rows = detect_video(video, self.manager.get(selected), output, interval_seconds=interval, conf=conf, analysis_mode=analysis_mode)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return rows, pd.DataFrame(rows), output / "annotated_video.mp4", output / "video_detection_predictions.csv", folder
