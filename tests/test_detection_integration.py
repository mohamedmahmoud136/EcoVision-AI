import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from app.config import DETECTION_MODEL_CHECKPOINTS, MODEL_CHECKPOINTS
from app.core.detection_model_manager import DetectionModelManager
from app.core.model_manager import ModelManager
from app.services.classification_service import ClassificationService
from app.services.detection_service import DetectionService
from app.services.model_comparison_service import ModelComparisonService


def _make_upload(name: str, payload: bytes):
    class Upload:
        def __init__(self, filename: str, data: bytes) -> None:
            self.name = filename
            self._data = data

        def getvalue(self) -> bytes:
            return self._data

    return Upload(name, payload)


def test_classification_inference_both_models_and_switching(tmp_path: Path) -> None:
    sample = tmp_path / "sample.jpg"
    Image.new("RGB", (224, 224), color=(120, 160, 100)).save(sample)

    manager = ModelManager(MODEL_CHECKPOINTS)
    assert set(manager.available_models()) == {"ResNet50", "EfficientNetB0"}
    service = ClassificationService(manager)

    res_resnet = service.predict_image(sample, model_name="ResNet50")
    res_effnet = service.predict_image(sample, model_name="EfficientNetB0")
    assert res_resnet["status"] == "ok" and res_resnet["predicted_class"]
    assert res_effnet["status"] == "ok" and res_effnet["predicted_class"]
    assert manager.get("ResNet50") is manager.get("ResNet50")


def test_detection_inference_both_yolo_models_switching_and_upload(tmp_path: Path) -> None:
    test_images = sorted((Path("datasets/detection/taco-yolo/images/test")).rglob("*.jpg"))
    assert test_images, "Expected TACO-YOLO test images to exist"
    sample_path = test_images[0]

    manager = DetectionModelManager(DETECTION_MODEL_CHECKPOINTS)
    assert manager.available_models() == ["YOLO11s", "YOLO11n"]
    assert manager.default_model() == "YOLO11s"
    service = DetectionService(manager)

    # Default model (YOLO11s)
    taco_class_names = manager.get("YOLO11s").class_names
    assert len(taco_class_names) == 60
    assert taco_class_names[:2] == ["Aluminium foil", "Battery"]
    res_s = service.detect_image(sample_path, conf=0.10)
    assert res_s["status"] == "ok"
    assert res_s["model"] == "yolo11s"
    assert res_s["annotated_image"] is not None

    # Switch to YOLO11n
    assert manager.get("YOLO11n").class_names == taco_class_names
    res_n = service.detect_image(sample_path, model_name="YOLO11n", conf=0.10)
    assert res_n["status"] == "ok"
    assert res_n["model"] == "yolo11n"
    assert manager.get("YOLO11s") is manager.get("YOLO11s")

    # Upload flow + unsupported file handling
    upload_ok = _make_upload("test.jpg", sample_path.read_bytes())
    res_upload = service.detect_upload(upload_ok, model_name="YOLO11s", conf=0.10)
    assert res_upload["status"] == "ok"

    upload_bad = _make_upload("notes.txt", b"not an image")
    res_bad = service.detect_upload(upload_bad, model_name="YOLO11s")
    assert res_bad["status"] == "error"
    assert "Unsupported" in res_bad["error"]


def test_detection_video_and_missing_checkpoint_handling(tmp_path: Path) -> None:
    missing_mgr = DetectionModelManager({"MissingYOLO": tmp_path / "missing.pt"})
    assert missing_mgr.available_models() == []
    assert missing_mgr.status() == {"MissingYOLO": "missing"}
    with pytest.raises(FileNotFoundError):
        missing_mgr.get("MissingYOLO")

    # Video detection smoke test using real YOLO11n checkpoint
    vid_path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (64, 64))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    service = DetectionService(DetectionModelManager({"YOLO11s": DETECTION_MODEL_CHECKPOINTS["YOLO11s"], "YOLO11n": DETECTION_MODEL_CHECKPOINTS["YOLO11n"]}))

    # 1) Blank video (no detections) -> still produces valid H.264 MP4
    rows, df, out_vid, out_csv, folder = service.detect_video(
        _make_upload("tiny.avi", vid_path.read_bytes()),
        model_name="YOLO11s",
        interval=0.5,
        conf=0.25,
    )
    try:
        assert len(rows) == 2 and df.iloc[0]["model"] == "yolo11s"
        assert out_vid.is_file() and out_vid.stat().st_size > 0
        assert out_csv.is_file()
        from src.utils.video_encoding import inspect_video_file
        meta = inspect_video_file(out_vid)
        assert meta["frame_count"] == 2 and meta["duration_seconds"] > 0
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    # 2) Valid MP4 built from real TACO test image -> YOLO11s detection + H.264 playback check
    # 10 frames @ 5.0 FPS = 2.0s video, sampled at 1.0s -> 2 analyzed frames, 10 output frames at 5.0 FPS
    test_images = sorted((Path("datasets/detection/taco-yolo/images/test")).rglob("*.jpg"))
    frame_bgr = cv2.resize(cv2.imread(str(test_images[0])), (320, 240))
    mp4_path = tmp_path / "real_sample.mp4"
    mp4_writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240))
    assert mp4_writer.isOpened()
    for _ in range(10):
        mp4_writer.write(frame_bgr)
    mp4_writer.release()

    rows2, _, out_vid2, _, folder2 = service.detect_video(
        _make_upload("real_sample.mp4", mp4_path.read_bytes()),
        model_name="YOLO11s",
        interval=1.0,
        conf=0.10,
    )
    try:
        assert len(rows2) == 2
        meta2 = inspect_video_file(out_vid2)
        assert meta2["frame_count"] == 10
        assert abs(meta2["fps"] - 5.0) < 0.05
        assert abs(meta2["duration_seconds"] - 2.0) < 0.1
        assert out_vid2.read_bytes()[:8].endswith(b"ftyp")

        summary_file = out_vid2.parent / "video_processing_summary.json"
        assert summary_file.is_file()
        import json
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        assert summary["original_frame_count"] == 10
        assert summary["output_frame_count"] == 10
        assert summary["frames_analyzed"] == 2
        assert abs(summary["original_fps"] - 5.0) < 0.05
        assert abs(summary["output_fps"] - 5.0) < 0.05
        assert abs(summary["original_duration_seconds"] - summary["output_duration_seconds"]) < 0.1
        assert summary["total_processing_seconds"] >= 0
    finally:
        shutil.rmtree(folder2, ignore_errors=True)

    # 3) Smooth mode processes each frame in sequence so ByteTrack can retain
    # IDs.  This is a real TACO waste image encoded as a moving video stream;
    # its crop shifts horizontally between frames instead of repeating isolated
    # sampled images.
    moving_path = tmp_path / "moving_taco_waste.mp4"
    source_image = cv2.imread(str(test_images[0]))
    source_image = cv2.resize(source_image, (400, 260))
    moving_writer = cv2.VideoWriter(
        str(moving_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240)
    )
    assert moving_writer.isOpened()
    for offset in range(10):
        moving_writer.write(source_image[10:250, offset * 4:offset * 4 + 320])
    moving_writer.release()

    rows3, _, out_vid3, _, folder3 = service.detect_video(
        _make_upload("moving_taco_waste.mp4", moving_path.read_bytes()),
        model_name="YOLO11n",
        conf=0.10,
        analysis_mode="smooth",
    )
    try:
        assert len(rows3) == 10
        track_ids = [track_id for row in rows3 for track_id in row["tracking_ids"]]
        assert track_ids, "Expected at least one real YOLO11n tracking detection."
        assert len(set(track_ids)) < len(track_ids), "At least one ByteTrack ID should persist across frames."
        meta3 = inspect_video_file(out_vid3)
        assert meta3["frame_count"] == 10
        assert abs(meta3["fps"] - 5.0) < 0.05
        summary3 = json.loads((out_vid3.parent / "video_processing_summary.json").read_text(encoding="utf-8"))
        assert summary3["analysis_mode"] == "smooth"
        assert summary3["frames_analyzed"] == 10
    finally:
        shutil.rmtree(folder3, ignore_errors=True)


def test_detection_comparison_loader_and_streamlit_pages() -> None:
    comp = ModelComparisonService()
    assert not comp.detection_metrics().empty
    assert comp.detection_summary().get("selected_model") == "yolo11s"
    assert len(comp.detection_per_class("yolo11s")) == 60

    app_main = Path(__file__).resolve().parents[1] / "app" / "main.py"
    at = AppTest.from_file(str(app_main), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.sidebar) == 0, "Expected no sidebar widgets in redesigned UI"
    overview_markdown = "\n".join(m.value for m in at.markdown)
    assert "best.pt" not in overview_markdown, "Overview must not expose internal checkpoint filenames"

    for page_name in (
        "Image Classification",
        "Batch Classification",
        "Object Detection",
        "Video Analysis",
        "Model Intelligence",
        "Overview",
    ):
        nav_btn = next(b for b in at.button if b.label == page_name)
        nav_btn.click().run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
