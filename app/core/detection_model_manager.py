from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from app.config import (
    DEFAULT_DETECTION_MODEL,
    DETECTION_MODEL_CHECKPOINTS,
    DETECTION_MODEL_KEYS,
    DETECTION_RESULTS_DIR,
)
from src.detection.inference import WasteDetector


class DetectionModelManager:
    """Discover and lazily load the registered YOLO11 detection checkpoints."""

    def __init__(
        self,
        checkpoints: dict[str, Path] | None = None,
        results_dir: Path = DETECTION_RESULTS_DIR,
        device: str = "auto",
    ) -> None:
        self.checkpoints = checkpoints or DETECTION_MODEL_CHECKPOINTS
        self.results_dir = results_dir
        self.device = device
        self._loaded: dict[tuple[str, str], WasteDetector] = {}

    def available_models(self) -> list[str]:
        return [name for name, path in self.checkpoints.items() if path.is_file()]

    def default_model(self) -> str | None:
        available = self.available_models()
        if DEFAULT_DETECTION_MODEL in available:
            return DEFAULT_DETECTION_MODEL
        return available[0] if available else None

    def discover(self) -> dict[str, dict[str, Any]]:
        items: dict[str, dict[str, Any]] = {}
        for name, path in self.checkpoints.items():
            key = DETECTION_MODEL_KEYS.get(name, name.lower())
            summary_path = self.results_dir / f"{key}_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
            items[name] = {
                "key": key,
                "checkpoint": path,
                "available": path.is_file(),
                "size_mb": path.stat().st_size / 1024**2 if path.is_file() else None,
                "summary": summary,
            }
        return items

    def get(self, name: str, device: str | None = None) -> WasteDetector:
        if name not in self.checkpoints:
            raise KeyError(f"Unknown detection model: {name}")
        checkpoint = self.checkpoints[name]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Detection checkpoint for {name} is missing: {checkpoint}")
        selected_device = device or self.device
        effective = ("cuda" if torch.cuda.is_available() else "cpu") if selected_device == "auto" else selected_device
        cache_key = (str(checkpoint.resolve()), effective)
        if cache_key not in self._loaded:
            model_key = DETECTION_MODEL_KEYS.get(name, name.lower())
            self._loaded[cache_key] = WasteDetector(checkpoint, device=effective, model_name=model_key)
        return self._loaded[cache_key]

    def status(self) -> dict[str, str]:
        return {
            name: (
                "loaded"
                if any(k[0] == str(path.resolve()) for k in self._loaded)
                else "available"
                if path.is_file()
                else "missing"
            )
            for name, path in self.checkpoints.items()
        }
