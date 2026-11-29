import json
from pathlib import Path

from PIL import Image

from src.detection.dataset_cleaning import DetectionCleaningConfig, run_detection_dataset_cleaning


def _save_image(path: Path, size: tuple[int, int] = (100, 80), exif_orientation: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, color=(120, 170, 210))
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        image.save(path, exif=exif)
    else:
        image.save(path)


def _run_cleaning(tmp_path: Path, coco: dict, image_specs: list[tuple[str, tuple[int, int], int | None]]) -> tuple[dict, Path, Path, Path]:
    source = tmp_path / "source"
    data = source / "data"
    for rel_path, size, orientation in image_specs:
        _save_image(data / rel_path, size=size, exif_orientation=orientation)
    source_json = data / "annotations.json"
    source_json.write_text(json.dumps(coco), encoding="utf-8")
    original_bytes = source_json.read_bytes()

    cleaned = tmp_path / "cleaned"
    results = tmp_path / "results"
    review = tmp_path / "review"
    audit = tmp_path / "cleaned_audit"
    summary = run_detection_dataset_cleaning(
        DetectionCleaningConfig(
            source_dir=source,
            cleaned_dir=cleaned,
            results_dir=results,
            review_dir=review,
            cleaned_audit_dir=audit,
            review_samples_per_group=1,
        )
    )
    assert source_json.read_bytes() == original_bytes
    return summary, cleaned, results, review


def test_cleaning_correct_dimensions_preserves_all_without_changes(tmp_path: Path) -> None:
    coco = {
        "images": [{"id": 1, "file_name": "batch_1/ok.jpg", "width": 100, "height": 80}],
        "categories": [{"id": 0, "name": "Bottle"}, {"id": 1, "name": "Can"}],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 0, "bbox": [5, 5, 20, 15], "area": 300, "segmentation": [[5, 5, 25, 5, 25, 20, 5, 20]]},
        ],
    }
    summary, cleaned, results, _ = _run_cleaning(tmp_path, coco, [("batch_1/ok.jpg", (100, 80), None)])
    cleaned_coco = json.loads((cleaned / "data" / "annotations.json").read_text(encoding="utf-8"))

    assert summary["counts"]["retained_annotations"] == 1
    assert summary["counts"]["corrected_annotations"] == 0
    assert summary["counts"]["excluded_annotations"] == 0
    assert summary["re_audit"]["remaining_validation_errors"] == 0
    assert cleaned_coco["annotations"][0]["bbox"] == [5, 5, 20, 15]
    assert len((results / "correction_log.csv").read_text(encoding="utf-8").strip().splitlines()) == 1
    assert len((results / "exclusion_log.csv").read_text(encoding="utf-8").strip().splitlines()) == 1


def test_cleaning_exif_swapped_dimensions_preserves_valid_boxes(tmp_path: Path) -> None:
    coco = {
        "images": [{"id": 1, "file_name": "batch_1/oriented.jpg", "width": 100, "height": 80}],
        "categories": [{"id": 0, "name": "Bottle"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 10, 70, 50], "segmentation": [[10, 10, 80, 10, 80, 60, 10, 60]]},
        ],
    }
    summary, cleaned, _, review = _run_cleaning(tmp_path, coco, [("batch_1/oriented.jpg", (80, 100), 6)])
    cleaned_coco = json.loads((cleaned / "data" / "annotations.json").read_text(encoding="utf-8"))

    assert summary["investigation"]["dimension_mismatch_images"] == 1
    assert summary["investigation"]["exif_normalized_matches"] == 1
    assert summary["counts"]["retained_annotations"] == 1
    assert summary["counts"]["excluded_annotations"] == 0
    assert summary["re_audit"]["dimension_mismatches"] == 0
    assert summary["re_audit"]["remaining_validation_errors"] == 0
    assert cleaned_coco["annotations"][0]["bbox"] == [10, 10, 70, 50]
    assert (review / "review_manifest.csv").is_file()


def test_cleaning_clips_out_of_bounds_boxes_and_segmentations(tmp_path: Path) -> None:
    coco = {
        "images": [{"id": 1, "file_name": "batch_1/clip.jpg", "width": 100, "height": 80}],
        "categories": [{"id": 9, "name": "Can"}],
        "annotations": [
            {"id": 2, "image_id": 1, "category_id": 9, "bbox": [-1, 2, 11, 8], "segmentation": [[-1, 2, 10, 2, 10, 10, -1, 10]]},
        ],
    }
    summary, cleaned, results, _ = _run_cleaning(tmp_path, coco, [("batch_1/clip.jpg", (100, 80), None)])
    cleaned_coco = json.loads((cleaned / "data" / "annotations.json").read_text(encoding="utf-8"))
    ann = cleaned_coco["annotations"][0]

    assert summary["counts"]["boundary_repairs"] == 1
    assert summary["counts"]["excluded_annotations"] == 0
    assert summary["re_audit"]["remaining_validation_errors"] == 0
    assert ann["bbox"] == [0.0, 2.0, 10.0, 8.0]
    assert ann["area"] == 80.0
    assert ann["segmentation"] == [[0.0, 2.0, 10.0, 2.0, 10.0, 10.0, 0.0, 10.0]]
    assert "bbox_and_segmentation" in (results / "correction_log.csv").read_text(encoding="utf-8")


def test_cleaning_excludes_invalid_and_unrepairable_boxes(tmp_path: Path) -> None:
    coco = {
        "images": [{"id": 1, "file_name": "batch_1/invalid.jpg", "width": 100, "height": 80}],
        "categories": [{"id": 1, "name": "Bottle"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [110, 5, 10, 10]},
            {"id": 3, "image_id": 1, "category_id": 1, "bbox": [10, 10, 0, 5]},
            {"id": 4, "image_id": 1, "category_id": 1, "bbox": [10, 10, 5]},
            {"id": 5, "image_id": 1, "category_id": 1, "bbox": [10, 10, 10, 10], "segmentation": [[10, 10, 20, 10]]},
        ],
    }
    summary, cleaned, results, _ = _run_cleaning(tmp_path, coco, [("batch_1/invalid.jpg", (100, 80), None)])
    cleaned_coco = json.loads((cleaned / "data" / "annotations.json").read_text(encoding="utf-8"))

    assert summary["counts"]["retained_annotations"] == 1
    assert summary["counts"]["excluded_annotations"] == 4
    assert summary["counts"]["images_requiring_manual_review"] == 1
    assert summary["re_audit"]["remaining_validation_errors"] == 0
    assert [a["id"] for a in cleaned_coco["annotations"]] == [1]
    exclusion_text = (results / "exclusion_log.csv").read_text(encoding="utf-8")
    assert exclusion_text.count("unsafe_boundary_or_segmentation_repair") == 4


def test_cleaning_preserves_source_immutability_and_repairs_duplicate_ids(tmp_path: Path) -> None:
    coco = {
        "images": [{"id": 7, "file_name": "batch_1/dup.jpg", "width": 100, "height": 80}],
        "categories": [{"id": 0, "name": "Bottle"}, {"id": 9, "name": "Can"}],
        "annotations": [
            {"id": 2, "image_id": 7, "category_id": 0, "bbox": [5, 5, 10, 10]},
            {"id": 2, "image_id": 7, "category_id": 9, "bbox": [20, 20, 10, 10]},
        ],
    }
    summary, cleaned, results, _ = _run_cleaning(tmp_path, coco, [("batch_1/dup.jpg", (100, 80), None)])
    cleaned_coco = json.loads((cleaned / "data" / "annotations.json").read_text(encoding="utf-8"))

    assert [c["id"] for c in cleaned_coco["categories"]] == [0, 9]
    assert [img["id"] for img in cleaned_coco["images"]] == [7]
    assert len({a["id"] for a in cleaned_coco["annotations"]}) == 2
    assert summary["counts"]["annotation_id_repairs"] == 1
    assert summary["re_audit"]["duplicate_annotation_ids"] == 0
    assert summary["re_audit"]["all_images_present"] is True
    assert (cleaned / "data" / "images" / "batch_1" / "dup.jpg").is_file()
    assert (results / "before_after_summary.json").is_file()
    assert "duplicate_annotation_id" in (results / "correction_log.csv").read_text(encoding="utf-8")
