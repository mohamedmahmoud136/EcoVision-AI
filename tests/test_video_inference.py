from pathlib import Path

import cv2
import numpy as np

from src.classification.video_inference import classify_video


class _FakeClassifier:
    architecture = "resnet50"

    def predict_many(self, paths, top_k=3, batch_size=32):
        return [
            {
                "status": "ok",
                "predicted_class": "plastic",
                "confidence": 0.8,
                "top_k": [{"class_name": "plastic", "confidence": 0.8}],
            }
            for _ in paths
        ]


def test_video_inference_samples_frames_and_saves_report(tmp_path: Path) -> None:
    video = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 48)
    )
    assert writer.isOpened()
    for index in range(15):
        writer.write((index * 10 % 255) * np.ones((48, 64, 3), dtype="uint8"))
    writer.release()

    output = tmp_path / "video-results"
    rows = classify_video(video, _FakeClassifier(), output, frame_interval_seconds=1.0)

    assert len(rows) >= 3
    assert rows[0]["timestamp_seconds"] == 0
    assert all(row["status"] == "ok" for row in rows)
    assert all(row["predicted_class"] == "plastic" for row in rows)
    assert (output / "video_frame_predictions.csv").is_file()
    assert (output / "annotated_video.mp4").is_file()
    assert (output / "video_processing_summary.json").is_file()
    assert any(output.glob("annotated_*.jpg"))

    from src.utils.video_encoding import inspect_video_file
    meta = inspect_video_file(output / "annotated_video.mp4")
    assert meta["frame_count"] == 15
    assert abs(meta["fps"] - 5.0) < 0.05
    assert abs(meta["duration_seconds"] - 3.0) < 0.1


def test_video_inference_rejects_missing_video_and_bad_interval(tmp_path: Path) -> None:
    try:
        classify_video(tmp_path / "missing.mp4", _FakeClassifier(), tmp_path / "out")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Missing video should fail clearly")

    video = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (16, 16))
    writer.write(np.zeros((16, 16, 3), dtype="uint8"))
    writer.release()
    try:
        classify_video(video, _FakeClassifier(), tmp_path / "out", frame_interval_seconds=0)
    except ValueError as exc:
        assert "greater than zero" in str(exc)
    else:
        raise AssertionError("Nonpositive interval should fail clearly")
