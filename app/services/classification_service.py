from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from app.core.model_manager import ModelManager


class ClassificationService:
    def __init__(self, manager: ModelManager) -> None:
        self.manager = manager

    def predict_image(self, image_path: str | Path, model_name: str = "ResNet50", top_k: int = 3) -> dict[str, Any]:
        try:
            return self.manager.get(model_name).predict_one(image_path, top_k=top_k)
        except Exception as exc:
            return {"status": "error", "error": str(exc), "image_path": str(image_path)}

    def predict_batch(self, image_paths, model_name: str = "ResNet50", top_k: int = 3, batch_size: int = 16):
        paths = list(image_paths)
        try:
            return self.manager.get(model_name).predict_many(paths, top_k=top_k, batch_size=batch_size)
        except Exception as exc:
            return [{"status": "error", "error": str(exc), "image_path": str(path)} for path in paths]

    def predict_top_k(self, image_path: str | Path, model_name: str = "ResNet50", top_k: int = 3):
        result = self.predict_image(image_path, model_name, top_k)
        return result.get("top_k", []) if result["status"] == "ok" else result

    def predict_uploads(self, uploads, model_name: str = "ResNet50", batch_size: int = 16, progress=None):
        with tempfile.TemporaryDirectory(prefix="smart_waste_uploads_") as tmp:
            paths = []
            for index, upload in enumerate(uploads):
                suffix = Path(upload.name).suffix or ".img"
                path = Path(tmp) / f"{index}{suffix}"
                path.write_bytes(upload.getvalue())
                paths.append(path)
            rows = []
            chunk_size = max(1, batch_size)
            for start in range(0, len(paths), chunk_size):
                chunk = paths[start:start + chunk_size]
                chunk_rows = self.predict_batch(chunk, model_name, batch_size=chunk_size)
                for row, upload in zip(chunk_rows, uploads[start:start + chunk_size]):
                    row["filename"] = upload.name
                rows.extend(chunk_rows)
                if progress:
                    progress(min(start + chunk_size, len(paths)), len(paths))
            return rows

    def get_model_info(self, model_name: str):
        item = self.manager.discover()[model_name]
        item["class_names"] = item["class_names"] or self.manager.get(model_name).class_names
        return item
