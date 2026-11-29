import json
from pathlib import Path

from PIL import Image

from src.detection.dataset_audit import DetectionAuditConfig, run_detection_dataset_audit


def _image(path: Path, size=(100, 80)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(100, 150, 200)).save(path)


def test_coco_audit_reports_missing_images_and_invalid_annotations(tmp_path: Path) -> None:
    dataset = tmp_path / "taco"; data = dataset / "data"; output = tmp_path / "audit"
    _image(data / "batch_1" / "one.jpg")
    _image(data / "batch_1" / "two.jpg", (60, 50))
    coco = {
        "images": [
            {"id": 1, "file_name": "batch_1/one.jpg", "width": 100, "height": 80},
            {"id": 2, "file_name": "batch_1/two.jpg", "width": 60, "height": 50},
            {"id": 3, "file_name": "batch_1/missing.jpg", "width": 20, "height": 20},
        ],
        "categories": [{"id": 1, "name": "Bottle"}, {"id": 2, "name": "Can"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 30, 20]},
            {"id": 2, "image_id": 1, "category_id": 99, "bbox": [1, 1, 5, 5]},
            {"id": 3, "image_id": 1, "category_id": 1, "bbox": [95, 5, 10, 5]},
            {"id": 4, "image_id": 2, "category_id": 2, "bbox": [1, 2, 0, 10]},
            {"id": 5, "image_id": 999, "category_id": 1, "bbox": [1, 2, 5, 6]},
            {"id": 6, "image_id": 1, "category_id": 1, "bbox": [1, 2, 3]},
        ],
    }
    (data / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    summary = run_detection_dataset_audit(DetectionAuditConfig(dataset_dir=dataset, output_dir=output, annotated_samples=3))

    assert summary["counts"] == {"images_declared": 3, "annotations_declared": 6, "categories_declared": 2}
    checks = summary["validation"]
    assert checks["missing_image_files"] == 1
    assert checks["images_without_annotations"] == 1
    assert checks["valid_annotations"] == 1 and checks["invalid_annotations"] == 5
    assert checks["invalid_category_ids"] == 1
    assert checks["bbox_outside_coco_boundaries"] == 1
    assert checks["bbox_outside_actual_image_boundaries"] == 1
    assert checks["nonpositive_bbox_dimensions"] == 1
    assert checks["unknown_image_ids"] == 1
    assert checks["invalid_bbox_format"] == 1
    for name in ["dataset_summary.json", "category_distribution.csv", "annotation_validation.csv", "missing_images.csv", "images_without_annotations.csv", "image_inventory.csv", "detection_audit_report.md", "category_distribution.png", "objects_per_image.png", "bbox_width_height_distribution.png", "bbox_area_distribution.png", "representative_annotated_images.png"]:
        assert (output / name).is_file(), name


def test_coco_audit_reports_duplicate_ids_and_filenames(tmp_path: Path) -> None:
    dataset = tmp_path / "taco"; data = dataset / "data"; output = tmp_path / "audit"
    _image(data / "a.jpg")
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 80}, {"id": 1, "file_name": "a.jpg", "width": 100, "height": 80}],
            "categories": [{"id": 1, "name": "Bottle"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2]}, {"id": 1, "image_id": 1, "category_id": 1, "bbox": [2, 2, 3, 3]}]}
    (data / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")
    summary = run_detection_dataset_audit(DetectionAuditConfig(dataset_dir=dataset, output_dir=output, annotated_samples=1))
    assert summary["validation"]["duplicate_image_ids"] == 1
    assert summary["validation"]["duplicate_image_filenames"] == 1
    assert summary["validation"]["duplicate_annotation_ids"] == 1
