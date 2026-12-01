from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

import app.config as app_config
from app.config import (
    COCO_DETECTION_MODEL_NAME,
    COCO_DETECTION_MODEL_SOURCE,
    DETECTION_MODEL_CHECKPOINTS,
)
from app.core.detection_model_manager import (
    DetectionModelLoadError,
    DetectionModelManager,
)
from app.services.detection_service import DetectionService
from src.utils.video_encoding import inspect_video_file
from streamlit.testing.v1 import AppTest


COCO_NAMES = {
    class_id: ("person" if class_id == 0 else "bicycle" if class_id == 1 else f"coco-{class_id}")
    for class_id in range(80)
}
TACO_NAMES = {0: "plastic", 1: "metal"}


class _FakeBoxes:
    def __init__(self, track_id: int | None = None) -> None:
        self.xyxy = np.array([[5.0, 6.0, 30.0, 32.0]])
        self.conf = np.array([0.91])
        self.cls = np.array([0])
        self.id = np.array([track_id]) if track_id is not None else None

    def __len__(self) -> int:
        return len(self.xyxy)


class _FakeResult:
    def __init__(self, names: dict[int, str], track_id: int | None = None) -> None:
        self.boxes = _FakeBoxes(track_id)
        self.names = names


class _FakeYOLO:
    def __init__(self, source: str, loaded_sources: list[str]) -> None:
        loaded_sources.append(source)
        self.names = COCO_NAMES if source == COCO_DETECTION_MODEL_SOURCE else TACO_NAMES
        self.predict_devices: list[str | int] = []
        self.predictor = None

    def predict(self, **kwargs):
        self.predict_devices.append(kwargs["device"])
        return [_FakeResult(self.names)]

    def track(self, **kwargs):
        self.predict_devices.append(kwargs["device"])
        return [_FakeResult(self.names, track_id=17)]


def _install_fake_yolo(monkeypatch, loaded_sources: list[str]) -> list[_FakeYOLO]:
    import ultralytics

    loaded_models: list[_FakeYOLO] = []

    def create_model(source: str) -> _FakeYOLO:
        model = _FakeYOLO(source, loaded_sources)
        loaded_models.append(model)
        return model

    monkeypatch.setattr(
        ultralytics,
        "YOLO",
        create_model,
    )
    return loaded_models


def _make_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 48))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()


def test_taco_and_coco_models_load_on_demand_and_cache(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loaded_sources: list[str] = []
    _install_fake_yolo(monkeypatch, loaded_sources)

    taco_checkpoint = tmp_path / "models" / "yolo11s" / "best.pt"
    taco_checkpoint.parent.mkdir(parents=True)
    taco_checkpoint.write_bytes(b"mock checkpoint")
    manager = DetectionModelManager({"YOLO11s": taco_checkpoint})

    assert manager.available_models() == ["YOLO11s"]
    assert manager.selectable_models() == ["YOLO11s", COCO_DETECTION_MODEL_NAME]
    assert loaded_sources == [], "Constructing the manager must not load or download either model."

    taco = manager.get("YOLO11s")
    assert taco is manager.get("YOLO11s")
    assert taco.class_names == ["plastic", "metal"]

    coco = manager.get(COCO_DETECTION_MODEL_NAME)
    assert coco is manager.get(COCO_DETECTION_MODEL_NAME)
    assert loaded_sources == [str(taco_checkpoint), COCO_DETECTION_MODEL_SOURCE]
    assert not (tmp_path / COCO_DETECTION_MODEL_SOURCE).exists()
    assert len(coco.class_names) == 80
    assert coco.class_names[:2] == ["person", "bicycle"]


def test_image_and_video_inference_keep_each_models_class_ids_and_cpu_device(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loaded_sources: list[str] = []
    loaded_models = _install_fake_yolo(monkeypatch, loaded_sources)

    taco_checkpoint = tmp_path / "taco-best.pt"
    taco_checkpoint.write_bytes(b"mock checkpoint")
    manager = DetectionModelManager({"YOLO11s": taco_checkpoint})
    service = DetectionService(manager)

    image_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 48), color=(60, 100, 80)).save(image_path)
    source_video = tmp_path / "sample.avi"
    _make_video(source_video)

    for model_name, expected_key, expected_class, mode in (
        ("YOLO11s", "yolo11s", "plastic", "fast"),
        (COCO_DETECTION_MODEL_NAME, "yolo11s-coco", "person", "smooth"),
    ):
        image_result = service.detect_image(image_path, model_name=model_name)
        assert image_result["status"] == "ok"
        assert image_result["model"] == expected_key
        assert image_result["detections"][0]["class_id"] == 0
        assert image_result["detections"][0]["class_name"] == expected_class

        rows, _, output_video, output_csv, temporary_folder = service.detect_video(
            _Upload(source_video.read_bytes()),
            model_name=model_name,
            interval=0.2,
            analysis_mode=mode,
        )
        try:
            assert output_video.is_file()
            assert output_csv.is_file()
            assert len(rows) == 3
            assert all(row["model"] == expected_key for row in rows)
            assert all(row["predicted_class"] == expected_class for row in rows)
            if mode == "smooth":
                assert all(row["tracking_ids"] == [17] for row in rows)
            video_meta = inspect_video_file(output_video)
            assert video_meta["frame_count"] == 3
            assert abs(video_meta["fps"] - 5.0) < 0.05
            assert abs(video_meta["duration_seconds"] - 0.6) < 0.1
            summary = json.loads(
                (output_video.parent / "video_processing_summary.json").read_text(
                    encoding="utf-8"
                )
            )
            assert summary["analysis_mode"] == mode
        finally:
            shutil.rmtree(temporary_folder, ignore_errors=True)

    assert loaded_sources == [str(taco_checkpoint), COCO_DETECTION_MODEL_SOURCE]
    assert all(device == "cpu" for model in loaded_models for device in model.predict_devices)


def test_coco_download_failure_has_a_clear_actionable_error(monkeypatch) -> None:
    import ultralytics

    def fail_to_load(source: str):
        raise OSError("network unavailable")

    monkeypatch.setattr(ultralytics, "YOLO", fail_to_load)
    manager = DetectionModelManager(checkpoints={})
    assert manager.available_models() == []
    assert manager.selectable_models() == [COCO_DETECTION_MODEL_NAME]

    with pytest.raises(DetectionModelLoadError, match="Check the network connection"):
        manager.get(COCO_DETECTION_MODEL_NAME)


def test_coco_weights_are_ignored_by_git() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    assert "/yolo11s.pt" in (repository_root / ".gitignore").read_text(encoding="utf-8")


def test_streamlit_modes_use_selected_model_and_run_in_cpu_mode(monkeypatch) -> None:
    loaded_sources: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delattr(app_config, "COCO_DETECTION_MODEL_NAME")

    import ultralytics

    def create_model(source: str):
        loaded_sources.append(source)
        names = COCO_NAMES if source == COCO_DETECTION_MODEL_SOURCE else TACO_NAMES
        return type("FakeYOLO", (), {"names": names})()

    monkeypatch.setattr(ultralytics, "YOLO", create_model)
    app_main = Path(__file__).resolve().parents[1] / "app" / "main.py"
    app = AppTest.from_file(str(app_main), default_timeout=30).run()
    assert not app.exception
    assert loaded_sources == [], "Starting on Overview must not load or download the COCO model."

    next(button for button in app.button if button.label == "Object Detection").click().run()
    assert not app.exception
    mode = next(widget for widget in app.radio if widget.label == "Detection mode")
    assert mode.options == ["Waste Detection - TACO", "General Object Detection - COCO"]
    assert loaded_sources == [str(DETECTION_MODEL_CHECKPOINTS["YOLO11s"].resolve())]

    mode.set_value("General Object Detection (COCO)").run()
    assert not app.exception
    assert loaded_sources[-1] == COCO_DETECTION_MODEL_SOURCE
    page_text = "\n".join(widget.value for widget in app.markdown)
    assert "Dataset:** COCO" in page_text
    assert "person, bicycle" in page_text

    next(button for button in app.button if button.label == "Video Analysis").click().run()
    assert not app.exception
    video_model = next(widget for widget in app.selectbox if widget.label == "Detection model")
    assert COCO_DETECTION_MODEL_NAME in video_model.options

    for label in ("Image Classification", "Batch Classification", "Model Intelligence", "Overview"):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception, f"The {label} workspace failed to render."


class _Upload:
    name = "sample.avi"

    def __init__(self, data: bytes) -> None:
        self._data = data

    def getvalue(self) -> bytes:
        return self._data
