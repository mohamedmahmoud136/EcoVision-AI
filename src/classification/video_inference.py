"""Frame-by-frame video classification using the shared image classifier.

This classifies each selected *whole frame*. It does not locate individual
objects in a frame.
"""

from __future__ import annotations

import csv
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2

from src.classification.inference import WasteClassifier
from src.utils.video_encoding import inspect_video_file, transcode_to_h264_mp4


def classify_video(
    video_path: str | Path,
    classifier: WasteClassifier,
    output_dir: str | Path,
    frame_interval_seconds: float = 1.0,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Sample video frames, classify them, and save a CSV plus annotated frames.

    Timestamps are derived from decoded frame indexes and the video's reported
    frame rate. The classifier's normal image transform resizes each frame.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    if frame_interval_seconds <= 0:
        raise ValueError("frame_interval_seconds must be greater than zero")
    if batch_size < 1:
        raise ValueError("batch_size must be at least one")
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        capture.release()
        raise ValueError(f"Video reports an invalid frame rate: {fps}")

    output_dir.mkdir(parents=True, exist_ok=True)
    total_start = time.perf_counter()
    temporary = tempfile.TemporaryDirectory(prefix="waste_video_frames_")
    temp_dir = Path(temporary.name)
    frame_paths: list[Path] = []
    records: list[dict[str, Any]] = []
    next_sample = 0.0
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = frame_index / fps
            if timestamp + 1e-9 >= next_sample:
                frame_path = temp_dir / f"frame_{frame_index:08d}.jpg"
                if not cv2.imwrite(str(frame_path), frame):
                    raise OSError(f"Could not write extracted frame {frame_index}")
                frame_paths.append(frame_path)
                records.append({
                    "frame_index": frame_index,
                    "timestamp_seconds": timestamp,
                    "frame_filename": frame_path.name,
                })
                next_sample += frame_interval_seconds
            frame_index += 1
    finally:
        capture.release()

    total_original_frames = frame_index
    try:
        predictions = classifier.predict_many(frame_paths, top_k=3, batch_size=batch_size)
        sampled_labels: dict[int, str] = {}
        inference_times_ms: list[float] = []
        for record, prediction, frame_path in zip(records, predictions, frame_paths):
            record.update({
                "model": classifier.architecture,
                "status": prediction["status"],
                "predicted_class": prediction.get("predicted_class"),
                "confidence": prediction.get("confidence"),
                "top3": prediction.get("top_k", []),
                "error": prediction.get("error", ""),
            })
            if prediction.get("inference_ms_per_image") is not None:
                inference_times_ms.append(float(prediction["inference_ms_per_image"]))
            frame = cv2.imread(str(frame_path))
            if frame is not None and prediction["status"] == "ok":
                label = f"{prediction['predicted_class']} {prediction['confidence']:.1%}"
                cv2.putText(frame, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.75, (0, 200, 0), 2, cv2.LINE_AA)
                annotated = output_dir / f"annotated_{frame_path.name}"
                cv2.imwrite(str(annotated), frame)
                record["annotated_frame"] = annotated.name
                record["frame_filename"] = annotated.name
                sampled_labels[int(record["frame_index"])] = label
            else:
                record["annotated_frame"] = ""
                record["frame_filename"] = ""

        output_meta: dict[str, Any] = {}
        if total_original_frames > 0 and records:
            raw_video = output_dir / "_raw_annotated.mp4"
            video_output = output_dir / "annotated_video.mp4"
            replay = cv2.VideoCapture(str(video_path))
            if not replay.isOpened():
                replay.release()
                raise ValueError(f"Could not reopen video for annotation export: {video_path}")
            writer = None
            idx = 0
            written_frames = 0
            try:
                while True:
                    ok, orig_frame = replay.read()
                    if not ok:
                        break
                    if writer is None:
                        h, w = orig_frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(raw_video),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            (w, h),
                        )
                        if not writer.isOpened():
                            raise OSError(f"Could not create annotated video: {raw_video}")
                    if idx in sampled_labels:
                        cv2.putText(
                            orig_frame,
                            sampled_labels[idx],
                            (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.75,
                            (0, 200, 0),
                            2,
                            cv2.LINE_AA,
                        )
                    writer.write(orig_frame)
                    written_frames += 1
                    idx += 1
            finally:
                replay.release()
                if writer is not None:
                    writer.release()

            if written_frames > 0:
                transcode_to_h264_mp4(raw_video, video_output, source_video_path=video_path)
                output_meta = inspect_video_file(video_output)

        total_processing_seconds = round(time.perf_counter() - total_start, 3)
        original_duration = round(total_original_frames / fps, 3) if total_original_frames > 0 else 0.0
        summary = {
            "original_fps": round(fps, 3),
            "output_fps": round(float(output_meta.get("fps", 0.0)), 3),
            "original_frame_count": total_original_frames,
            "output_frame_count": int(output_meta.get("frame_count", 0)),
            "frames_analyzed": len(records),
            "avg_inference_ms": round(sum(inference_times_ms) / len(inference_times_ms), 2) if inference_times_ms else 0.0,
            "total_processing_seconds": total_processing_seconds,
            "original_duration_seconds": original_duration,
            "output_duration_seconds": float(output_meta.get("duration_seconds", 0.0)),
        }
        (output_dir / "video_processing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        report_path = output_dir / "video_frame_predictions.csv"
        fieldnames = ["frame_index", "timestamp_seconds", "model", "frame_filename", "status",
                      "predicted_class", "confidence", "top3", "error", "annotated_frame"]
        with report_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for record in records:
                row = dict(record)
                row["top3"] = json.dumps(row.get("top3", []), ensure_ascii=False)
                writer.writerow(row)
        return records
    finally:
        temporary.cleanup()
