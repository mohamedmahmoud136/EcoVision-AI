from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from app.config import MODEL_CHECKPOINTS, MODEL_KEYS, MODEL_DIR
from src.classification.inference import WasteClassifier


class ModelManager:
    """Discover and lazily load the registered classifier checkpoints."""

    def __init__(self, checkpoints: dict[str, Path] | None = None, device: str = "auto") -> None:
        self.checkpoints = checkpoints or MODEL_CHECKPOINTS
        self.device = device
        self._loaded: dict[tuple[str, str], WasteClassifier] = {}

    def available_models(self) -> list[str]:
        return [name for name, path in self.checkpoints.items() if path.is_file()]

    def discover(self) -> dict[str, dict[str, Any]]:
        items = {}
        for name, path in self.checkpoints.items():
            metric_path = path.with_name(f"{path.stem.removesuffix('_best')}_test_metrics.json")
            metadata_path = path.with_name(f"{path.stem.removesuffix('_best')}_model_metadata.json")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
            metrics = json.loads(metric_path.read_text(encoding="utf-8")) if metric_path.is_file() else {}
            items[name] = {
                "key": MODEL_KEYS.get(name, path.stem.removesuffix("_best")),
                "checkpoint": path,
                "available": path.is_file(),
                "size_mb": path.stat().st_size / 1024**2 if path.is_file() else None,
                "class_names": metadata.get("class_names"),
                "label_map": metadata.get("label_map"),
                "metrics": metrics,
                "metadata": metadata,
            }
        return items

    def get(self, name: str, device: str | None = None) -> WasteClassifier:
        if name not in self.checkpoints:
            raise KeyError(f"Unknown classification model: {name}")
        checkpoint = self.checkpoints[name]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint for {name} is missing: {checkpoint}")
        selected_device = device or self.device
        effective = ("cuda" if torch.cuda.is_available() else "cpu") if selected_device == "auto" else selected_device
        key = (str(checkpoint.resolve()), effective)
        if key not in self._loaded:
            self._loaded[key] = WasteClassifier(checkpoint, device=effective)
        return self._loaded[key]

    def status(self) -> dict[str, str]:
        return {name: ("loaded" if any(k[0] == str(path.resolve()) for k in self._loaded) else
                       "available" if path.is_file() else "missing")
                for name, path in self.checkpoints.items()}
