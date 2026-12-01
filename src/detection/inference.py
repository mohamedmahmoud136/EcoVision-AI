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


def _class_color(class_id: int) -> tuple[int, int, int]:
    """Return a deterministic RGB colour for a detection class."""
    value = PALETTE[class_id % len(PALETTE)].lstrip("#")
    return tuple(int(value[offset : offset + 2], 16) for offset in (0, 2, 4))


def draw_detections(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    """Draw bounding boxes, class labels, and confidence scores on an RGB image."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    stroke = max(2, min(canvas.size) // 300)
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        color = _class_color(int(det["class_id"]))
        label = f"{det['class_name']}"
        if det.get("tracking_id") is not None:
            label += f" #{det['tracking_id']}"
        label += f" {det['confidence']:.2f}"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=stroke)
        text_box = draw.textbbox((0, 0), label)
        text_x, text_y = max(0.0, x1), max(0.0, y1 - (text_box[3] - text_box[1]) - 6)
        draw.rectangle((text_x, text_y, text_x + (text_box[2] - text_box[0]) + 6, text_y + (text_box[3] - text_box[1]) + 6), fill=color)
        draw.text((text_x + 3, text_y + 3), label, fill="white")
    return canvas


def draw_tracked_detections(frame_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    """Draw readable, class-coloured detection or tracking boxes on an OpenCV frame."""
    canvas = frame_bgr.copy()
    thickness = max(2, min(canvas.shape[:2]) // 300)
    for det in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in det["bbox"])
        rgb = _class_color(int(det["class_id"]))
        color = (rgb[2], rgb[1], rgb[0])
        label = str(det["class_name"])
        if det.get("tracking_id") is not None:
            label += f" #{det['tracking_id']}"
        label += f" {det['confidence']:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(height + baseline + 6, y1)
        cv2.rectangle(canvas, (x1, top - height - baseline - 6), (x1 + width + 8, top), color, -1)
        cv2.putText(canvas, label, (x1 + 4, top - baseline - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


class WasteDetector:
    """Wrapper around a local detector checkpoint or downloadable YOLO model."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "auto",
        model_name: str | None = None,
        allow_download: bool = False,
    ) -> None:
        self.model_source = str(checkpoint_path)
        self.checkpoint_path = Path(checkpoint_path)
        if not allow_download and not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Detection checkpoint not found: {self.checkpoint_path}")
        self.device = _resolve_device(device)
        self.model_name = model_name or self.checkpoint_path.parent.parent.name
        from ultralytics import YOLO

        self._model = YOLO(self.model_source)
        raw_names = getattr(self._model, "names", {}) or {}
        self.class_names = [raw_names[k] for k in sorted(raw_names)] if isinstance(raw_names, dict) else list(raw_names)

    @staticmethod
    def _detections_from_result(result: Any) -> list[dict[str, Any]]:
        if result.boxes is None:
            return []
        boxes = result.boxes
        names = result.names or {}
        ids = boxes.id.tolist() if getattr(boxes, "id", None) is not None else [None] * len(boxes)
        detections = []
        for coords, score, cls_val, track_id in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), ids):
            class_id = int(cls_val)
            detections.append({"class_id": class_id, "class_name": str(names.get(class_id, class_id)), "confidence": round(float(score), 4), "bbox": [round(float(value), 2) for value in coords], "tracking_id": int(track_id) if track_id is not None else None})
        return sorted(detections, key=lambda item: item["confidence"], reverse=True)

    def reset_tracker(self) -> None:
        """Clear ByteTrack state so tracking IDs never cross uploaded videos."""
        predictor = getattr(self._model, "predictor", None)
        for tracker in getattr(predictor, "trackers", []) or []:
            tracker.reset()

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

        detections = self._detections_from_result(results[0]) if results else []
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

    def track_frame(self, frame_bgr: np.ndarray, conf: float = 0.25, imgsz: int = 640) -> dict[str, Any]:
        """Track objects on one sequential BGR frame with persistent ByteTrack state."""
        start = time.perf_counter()
        results = self._model.track(source=frame_bgr, persist=True, tracker="bytetrack.yaml", conf=conf, imgsz=imgsz, device=self.device, verbose=False)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        detections = self._detections_from_result(results[0]) if results else []
        top = detections[0] if detections else None
        # Results only contain current-frame detections. Tracker-only predictions
        # are deliberately never rendered as confirmed detections.
        return {"status": "ok", "model": self.model_name, "detection_count": len(detections), "predicted_class": top["class_name"] if top else None, "confidence": top["confidence"] if top else None, "inference_ms_per_image": round(elapsed_ms, 2), "detections": detections, "annotated_frame": draw_tracked_detections(frame_bgr, detections)}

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
    analysis_mode: str = "fast",
) -> list[dict[str, Any]]:
    """Export original-FPS video using sampled detection or sequential ByteTrack tracking."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    if analysis_mode not in {"fast", "smooth"}:
        raise ValueError("analysis_mode must be either 'fast' or 'smooth'")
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
    if analysis_mode == "smooth":
        detector.reset_tracker()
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

            should_analyze = analysis_mode == "smooth" or frame_idx % step == 0
            if should_analyze:
                timestamp = round(frame_idx / fps, 3)
                if analysis_mode == "smooth":
                    result = detector.track_frame(frame_bgr, conf=conf, imgsz=imgsz)
                    out_frame_bgr = result["annotated_frame"]
                else:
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
                        "analysis_mode": analysis_mode,
                        "tracking_ids": [item["tracking_id"] for item in result.get("detections", []) if item.get("tracking_id") is not None],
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
        "analysis_mode": analysis_mode,
        "avg_inference_ms": round(sum(inference_times_ms) / len(inference_times_ms), 2) if inference_times_ms else 0.0,
        "total_processing_seconds": total_processing_seconds,
        "original_duration_seconds": original_duration,
        "output_duration_seconds": float(output_meta.get("duration_seconds", 0.0)),
    }
    (out_dir / "video_processing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out_dir / "video_detection_predictions.csv", index=False)
    return rows
