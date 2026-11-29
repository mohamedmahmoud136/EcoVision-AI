"""Focused tests for checkpoint loading and resilient batch inference."""

from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet50

from src.classification.inference import WasteClassifier


def _save_test_checkpoint(path: Path) -> None:
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    torch.save({
        "architecture": "resnet50",
        "class_names": ["battery", "cardboard", "plastic"],
        "label_map": {"battery": 0, "cardboard": 1, "plastic": 2},
        "input_size": 224,
        "model_state_dict": model.state_dict(),
    }, path)


def test_batch_inference_returns_top3_and_is_reproducible(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    _save_test_checkpoint(checkpoint)
    image_path = tmp_path / "valid.png"
    Image.new("RGB", (96, 128), color=(120, 160, 200)).save(image_path)

    classifier = WasteClassifier(checkpoint, device="cpu")
    first = classifier.predict_one(image_path)
    second = classifier.predict_one(image_path)

    assert first["status"] == "ok"
    assert len(first["top_k"]) == 3
    assert set(first["probability_distribution"]) == {"battery", "cardboard", "plastic"}
    assert abs(sum(first["probability_distribution"].values()) - 1.0) < 1e-5
    assert first["predicted_class"] == first["top_k"][0]["class_name"]
    assert first["confidence"] == second["confidence"]
    assert first["predicted_class"] == second["predicted_class"]


def test_batch_inference_keeps_invalid_images_as_error_records(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    _save_test_checkpoint(checkpoint)
    image_path = tmp_path / "valid.png"
    Image.new("RGB", (96, 128), color=(30, 90, 180)).save(image_path)
    invalid_path = tmp_path / "invalid.png"
    invalid_path.write_text("not an image", encoding="utf-8")

    classifier = WasteClassifier(checkpoint, device="cpu")
    results = classifier.predict_many([image_path, invalid_path], batch_size=2)

    assert len(results) == 2
    assert results[0]["status"] == "ok"
    assert results[1]["status"] == "error"
    assert "Could not load image" in results[1]["error"]


def test_inference_validates_parameters_and_handles_empty_batch(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    _save_test_checkpoint(checkpoint)
    classifier = WasteClassifier(checkpoint, device="cpu")

    assert classifier.predict_many([]) == []
    try:
        classifier.predict_many([], top_k=0)
    except ValueError as exc:
        assert "top_k" in str(exc)
    else:
        raise AssertionError("top_k=0 should fail")

    try:
        WasteClassifier(tmp_path / "missing.pt", device="cpu")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Missing checkpoint should fail")


def test_inference_resizes_varied_dimensions_and_confidences_are_probabilities(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    _save_test_checkpoint(checkpoint)
    image_paths = []
    for name, size in [("wide.png", (420, 40)), ("tall.png", (35, 390))]:
        path = tmp_path / name
        Image.new("RGB", size, color=(10, 130, 220)).save(path)
        image_paths.append(path)

    classifier = WasteClassifier(checkpoint, device="cpu")
    results = classifier.predict_many(image_paths, top_k=3, batch_size=2)
    assert all(result["status"] == "ok" for result in results)
    for result in results:
        confidences = [item["confidence"] for item in result["top_k"]]
        assert confidences == sorted(confidences, reverse=True)
        assert abs(sum(confidences) - 1.0) < 1e-5


def test_inference_reports_unsupported_non_image_file(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    _save_test_checkpoint(checkpoint)
    path = tmp_path / "unsupported.txt"
    path.write_text("not an image", encoding="utf-8")

    result = WasteClassifier(checkpoint, device="cpu").predict_one(path)
    assert result["status"] == "error"
