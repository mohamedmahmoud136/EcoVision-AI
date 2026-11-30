"""Behaviour tests for the sequential detection-video tracking path."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.detection.inference import detect_video, draw_tracked_detections
from src.utils.video_encoding import inspect_video_file


class _SequentialTracker:
    """A deterministic detector that models a brief missed detection."""

    model_name = "fake-yolo"

    def __init__(self) -> None:
        self.reset_calls = 0
        self.frames_seen = 0

    def reset_tracker(self) -> None:
        self.reset_calls += 1
        self.frames_seen = 0

    def track_frame(self, frame_bgr, conf=0.25, imgsz=640):
        index = self.frames_seen
        self.frames_seen += 1
        # Frame 2 is deliberately a detector miss.  No old box is returned or
        # drawn, while the later confirmed detection keeps the same tracker ID.
        detections = [] if index == 2 else [{
            "class_id": 4,
            "class_name": "plastic",
            "confidence": 0.91,
            "bbox": [8 + index, 8, 26 + index, 28],
            "tracking_id": 17,
        }]
        return {
            "status": "ok",
            "detection_count": len(detections),
            "predicted_class": "plastic" if detections else None,
            "confidence": 0.91 if detections else None,
            "inference_ms_per_image": 1.0,
            "detections": detections,
            "annotated_frame": draw_tracked_detections(frame_bgr, detections),
        }


def _moving_video(path: Path, frame_count: int = 5) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 48))
    assert writer.isOpened()
    for index in range(frame_count):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        cv2.rectangle(frame, (8 + index, 8), (26 + index, 28), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_smooth_tracking_resets_per_video_and_never_draws_stale_boxes(tmp_path: Path) -> None:
    source = tmp_path / "moving.avi"
    _moving_video(source)
    detector = _SequentialTracker()
    output = tmp_path / "output"

    rows = detect_video(source, detector, output, analysis_mode="smooth", conf=0.2)

    assert detector.reset_calls == 1
    assert detector.frames_seen == 5
    assert len(rows) == 5, "Smooth tracking must inspect every sequential frame."
    assert rows[0]["tracking_ids"] == [17]
    assert rows[2]["tracking_ids"] == [], "A missed detector frame must not reuse an old box."
    assert rows[3]["tracking_ids"] == [17]

    summary = json.loads((output / "video_processing_summary.json").read_text(encoding="utf-8"))
    assert summary["analysis_mode"] == "smooth"
    assert summary["original_frame_count"] == summary["output_frame_count"] == 5
    assert summary["frames_analyzed"] == 5
    assert abs(summary["original_fps"] - summary["output_fps"]) < 0.05
    assert abs(summary["original_duration_seconds"] - summary["output_duration_seconds"]) < 0.1
    assert inspect_video_file(output / "annotated_video.mp4")["frame_count"] == 5


def test_tracking_annotation_uses_class_colour_and_readable_label() -> None:
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    annotated = draw_tracked_detections(frame, [{
        "class_id": 2,
        "class_name": "metal",
        "confidence": 0.88,
        "bbox": [20, 30, 90, 70],
        "tracking_id": 9,
    }])

    # Class 2 is red (#e74c3c), stored as BGR in OpenCV.  The box and its
    # background are therefore deterministic rather than detection-order based.
    assert tuple(annotated[30, 20]) == (60, 76, 231)
    assert np.any(annotated != frame)
