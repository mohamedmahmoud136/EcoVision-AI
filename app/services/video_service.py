from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from src.classification.video_inference import classify_video


class VideoService:
    def __init__(self, manager) -> None:
        self.manager = manager

    def classify(self, upload, model_name: str, interval: float):
        folder = Path(tempfile.mkdtemp(prefix="smart_waste_video_"))
        video = folder / (Path(upload.name).name or "upload.mp4")
        video.write_bytes(upload.getvalue())
        output = folder / "output"
        try:
            rows = classify_video(video, self.manager.get(model_name), output, interval)
        except Exception:
            import shutil
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return rows, pd.DataFrame(rows), output / "annotated_video.mp4", output / "video_frame_predictions.csv", folder
