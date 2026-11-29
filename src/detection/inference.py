"""YOLO11 object detection inference helpers for images and sampled video frames."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from src.utils.video_encoding import inspect_video_file, transcode_to_h264_mp4

PALETTE = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12", "#9b59b6", "#1abc9c", "#e67e22"]


def _resolve_device(device: str) -> str | int:
    if device == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    return device


def draw_detections(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    """Draw bounding boxes, class labels, and confidence scores on an RGB image."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    stroke = max(2, min(canvas.size) // 300)
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox"]
        color = PALETTE[idx % len(PALETTE)]
        label = f"{det['class_name']} {det['confidence']:.2f}"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=stroke)
        draw.text((max(0.0, x1 + 2), max(0.0, y1 - 14)), label, fill=color)
    return canvas


class WasteDetector:
    """Lazy-friendly wrapper around a trained Ultralytics YOLO11 checkpoint."""

    def __init__(self, checkpoint_path: str | Path, device: str = "auto", model_name: str | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Detection checkpoint not found: {self.checkpoint_path}")
        self.device = _resolve_device(device)
        self.model_name = model_name or self.checkpoint_path.parent.parent.name
        from ultralytics import YOLO

        self._model = YOLO(str(self.checkpoint_path))
        raw_names = getattr(self._model, "names", {}) or {}
        self.class_names = [raw_names[k] for k in sorted(raw_names)] if isinstance(raw_names, dict) else list(raw_names)

    def predict_pil(self, image: Image.Image, conf: float = 0.25, imgsz: int = 640) -> dict[str, Any]:
        """Run object detection on an in-memory PIL image and return structured results."""
        rgb_image = image.convert("RGB")
        start = time.perf_counter()
        results = self._model.predict(
            source=rgb_image,
            conf=conf,
            imgsz=imgsz,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        detections: list[dict[str, Any]] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            names = results[0].names or {}
            xyxy_list = boxes.xyxy.tolist()
            conf_list = boxes.conf.tolist()
            cls_list = boxes.cls.tolist()
            for coords, score, cls_val in zip(xyxy_list, conf_list, cls_list):
                cls_id = int(cls_val)
                detections.append(
                    {
                        "class_id": cls_id,
                        "class_name": str(names.get(cls_id, cls_id)),
                        "confidence": round(float(score), 4),
                        "bbox": [round(float(v), 2) for v in coords],
                    }
                )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        top = detections[0] if detections else None
        annotated = draw_detections(rgb_image, detections)
        return {
            "status": "ok",
            "model": self.model_name,
            "image_width": rgb_image.width,
            "image_height": rgb_image.height,
            "inference_ms_per_image": round(elapsed_ms, 2),
            "detection_count": len(detections),
            "predicted_class": top["class_name"] if top else None,
            "confidence": top["confidence"] if top else None,
            "detections": detections,
            "annotated_image": annotated,
        }

    def predict_image(self, image_path: str | Path, conf: float = 0.25, imgsz: int = 640) -> dict[str, Any]:
        """Run object detection on a single image file and return structured results."""
        path = Path(image_path)
        if not path.is_file():
            return {"status": "error", "error": f"Image file not found: {path}", "detections": [], "detection_count": 0}
        try:
            with Image.open(path) as raw:
                image = ImageOps.exif_transpose(raw).convert("RGB")
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            return {"status": "error", "error": f"Unsupported or corrupt image: {exc}", "detections": [], "detection_count": 0}
        return self.predict_pil(image, conf=conf, imgsz=imgsz)


def detect_video(
    video_path: str | Path,
    detector: WasteDetector,
    output_dir: str | Path,
    interval_seconds: float = 1.0,
    conf: float = 0.25,
    imgsz: int = 640,
) -> list[dict[str, Any]]:
    """Run sampled-frame YOLO11 detection while preserving all original frames at original FPS."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(f"Video file not found: {source}")

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Could not open video file: {source}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 25.0
    step = max(1, int(round(fps * interval_seconds)))

    total_start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    inference_times_ms: list[float] = []
    writer = None
    raw_video = out_dir / "_raw_annotated.mp4"
    final_video = out_dir / "annotated_video.mp4"
    frame_idx = 0
    written_frames = 0
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break

            if writer is None:
                h, w = frame_bgr.shape[:2]
                writer = cv2.VideoWriter(
                    str(raw_video),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (w, h),
                )
                if not writer.isOpened():
                    raise OSError(f"Could not initialize video writer for {raw_video}")

            if frame_idx % step == 0:
                timestamp = round(frame_idx / fps, 3)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_frame = Image.fromarray(frame_rgb)
                result = detector.predict_pil(pil_frame, conf=conf, imgsz=imgsz)

                annotated_rgb = np.array(result.get("annotated_image") or pil_frame)
                out_frame_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
                inf_ms = result.get("inference_ms_per_image")
                if inf_ms is not None:
                    inference_times_ms.append(float(inf_ms))
                rows.append(
                    {
                        "frame_index": frame_idx,
                        "timestamp_seconds": timestamp,
                        "model": detector.model_name,
                        "detection_count": result["detection_count"],
                        "predicted_class": result.get("predicted_class"),
                        "confidence": result.get("confidence"),
                        "inference_ms_per_image": inf_ms,
                        "status": result["status"],
                    }
                )
            else:
                out_frame_bgr = frame_bgr

            writer.write(out_frame_bgr)
            written_frames += 1
            frame_idx += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    output_meta: dict[str, Any] = {}
    if written_frames > 0:
        transcode_to_h264_mp4(raw_video, final_video, source_video_path=source)
        output_meta = inspect_video_file(final_video)

    total_processing_seconds = round(time.perf_counter() - total_start, 3)
    original_duration = round(frame_idx / fps, 3) if frame_idx > 0 else 0.0
    summary = {
        "original_fps": round(fps, 3),
        "output_fps": round(float(output_meta.get("fps", 0.0)), 3),
        "original_frame_count": frame_idx,
        "output_frame_count": int(output_meta.get("frame_count", 0)),
        "frames_analyzed": len(rows),
        "avg_inference_ms": round(sum(inference_times_ms) / len(inference_times_ms), 2) if inference_times_ms else 0.0,
        "total_processing_seconds": total_processing_seconds,
        "original_duration_seconds": original_duration,
        "output_duration_seconds": float(output_meta.get("duration_seconds", 0.0)),
    }
    (out_dir / "video_processing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out_dir / "video_detection_predictions.csv", index=False)
    return rows
