"""Strictly read-only COCO dataset audit for the TACO trash dataset."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from src.detection.visualization import save_audit_visualizations
from src.utils.config import DETECTION_AUDIT_RESULTS_DIR, TACO_DATASET_DIR, ensure_dir


@dataclass(frozen=True)
class DetectionAuditConfig:
    dataset_dir: Path = TACO_DATASET_DIR
    output_dir: Path = DETECTION_AUDIT_RESULTS_DIR
    annotated_samples: int = 9


def _load_coco(annotation_path: Path) -> dict[str, Any]:
    if not annotation_path.is_file():
        raise FileNotFoundError(f"COCO annotations file not found: {annotation_path}")
    try:
        data = json.loads(annotation_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"Could not parse COCO JSON: {exc}") from exc
    required = {"images", "annotations", "categories"}
    missing = required - data.keys() if isinstance(data, dict) else required
    if missing:
        raise ValueError(f"COCO JSON is missing required keys: {sorted(missing)}")
    if not all(isinstance(data[key], list) for key in required):
        raise ValueError("COCO images, annotations, and categories must be lists")
    return data


def _inspect_images(images: list[dict[str, Any]], data_dir: Path) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for image in images:
        image_id = image.get("id")
        name = image.get("file_name")
        path = data_dir / str(name) if isinstance(name, str) else data_dir / ""
        record = {"image_id": image_id, "file_name": name, "coco_width": image.get("width"), "coco_height": image.get("height"),
                  "image_path": str(path), "is_missing": not path.is_file(), "is_corrupt": False, "error": "", "raw_width": None,
                  "raw_height": None, "exif_orientation": None, "actual_width": None, "actual_height": None, "dimensions_match_coco": False, "annotation_count": 0}
        if record["is_missing"]:
            record["error"] = "Referenced image file is missing"
        else:
            try:
                with Image.open(path) as source:
                    source.verify()
                with Image.open(path) as source:
                    record["raw_width"], record["raw_height"] = source.size
                    record["exif_orientation"] = int(source.getexif().get(274, 1))
                    normalized = ImageOps.exif_transpose(source)
                    record["actual_width"], record["actual_height"] = normalized.size
                    record["dimensions_match_coco"] = normalized.size == (image.get("width"), image.get("height"))
            except (OSError, UnidentifiedImageError, ValueError, SyntaxError) as exc:
                record["is_corrupt"] = True; record["error"] = f"{type(exc).__name__}: {exc}"
        records.append(record)
    return pd.DataFrame(records)


def _validate_annotations(annotations: list[dict[str, Any]], image_map: dict[Any, dict[str, Any]], categories: dict[Any, str], actual_dimensions: dict[Any, tuple[int, int]]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for annotation in annotations:
        annotation_id, image_id, category_id, bbox = annotation.get("id"), annotation.get("image_id"), annotation.get("category_id"), annotation.get("bbox")
        image = image_map.get(image_id)
        errors: list[str] = []
        x = y = width = height = None
        coco_width = coco_height = actual_width = actual_height = None
        if image is None: errors.append("unknown_image_id")
        if category_id not in categories: errors.append("invalid_category_id")
        if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(v, (int, float)) for v in bbox):
            errors.append("invalid_bbox_format")
        else:
            x, y, width, height = [float(value) for value in bbox]
            if width <= 0 or height <= 0: errors.append("nonpositive_bbox_dimensions")
            if image is not None and width > 0 and height > 0:
                coco_width, coco_height = image.get("width", 0), image.get("height", 0)
                actual_width, actual_height = actual_dimensions.get(image_id, (None, None))
                if x < 0 or y < 0 or x + width > coco_width or y + height > coco_height:
                    errors.append("bbox_outside_coco_boundaries")
                if actual_width is not None and (x < 0 or y < 0 or x + width > actual_width or y + height > actual_height):
                    errors.append("bbox_outside_actual_image_boundaries")
        records.append({"annotation_id": annotation_id, "image_id": image_id, "category_id": category_id, "category_name": categories.get(category_id),
                        "bbox_x": x, "bbox_y": y, "bbox_width": width, "bbox_height": height,
                        "bbox_area": width * height if width is not None and height is not None else None,
                        "declared_area": annotation.get("area"), "coco_image_width": coco_width, "coco_image_height": coco_height,
                        "actual_image_width": actual_width, "actual_image_height": actual_height, "is_valid": not errors, "validation_errors": "|".join(errors)})
    return pd.DataFrame(records)


def _write_report(summary: dict[str, Any], path: Path) -> None:
    counts = summary["counts"]; validation = summary["validation"]
    path.write_text("\n".join([
        "# TACO Detection Dataset Audit", "", "## Scope", "", "This audit reads COCO annotations and image files without changing original dataset files.", "",
        "## Dataset counts", "", f"- Images declared: {counts['images_declared']}", f"- Annotations declared: {counts['annotations_declared']}", f"- Categories declared: {counts['categories_declared']}",
        f"- Image files missing: {validation['missing_image_files']}", f"- Images without annotations: {validation['images_without_annotations']}",
        f"- Valid annotations: {validation['valid_annotations']}", f"- Invalid annotations: {validation['invalid_annotations']}", "",
        "## Validation", "", f"- COCO structural validation: {'PASS' if summary['coco_structure']['valid'] else 'FAIL'}",
        f"- Duplicate image IDs: {validation['duplicate_image_ids']}", f"- Duplicate image filenames: {validation['duplicate_image_filenames']}",
        f"- Duplicate annotation IDs: {validation['duplicate_annotation_ids']}", f"- Invalid category IDs: {validation['invalid_category_ids']}",
        f"- Invalid bounding box format: {validation['invalid_bbox_format']}", f"- Nonpositive bounding boxes: {validation['nonpositive_bbox_dimensions']}",
        f"- Bounding boxes outside COCO image dimensions: {validation['bbox_outside_coco_boundaries']}", f"- Bounding boxes outside actual decoded image dimensions: {validation['bbox_outside_actual_image_boundaries']}", f"- Annotation references to unknown images: {validation['unknown_image_ids']}",
        f"- EXIF-normalized image dimensions that differ from COCO metadata: {validation['dimension_mismatches']}", f"- Raw file dimensions that differ from COCO metadata: {validation['raw_dimension_mismatches']}", "",
        "## Artifacts", "", "CSV files contain every inventory and annotation validation record. Invalid records are retained with their validation errors.",
    ]), encoding="utf-8")


def run_detection_dataset_audit(config: DetectionAuditConfig | None = None) -> dict[str, Any]:
    cfg = config or DetectionAuditConfig(); annotation_path = cfg.dataset_dir / "data" / "annotations.json"; data_dir = cfg.dataset_dir / "data"
    coco = _load_coco(annotation_path); ensure_dir(cfg.output_dir)
    images, annotations, categories_raw = coco["images"], coco["annotations"], coco["categories"]
    image_map = {item.get("id"): item for item in images}; categories = {item.get("id"): item.get("name", "") for item in categories_raw}
    inventory = _inspect_images(images, data_dir)
    actual_dimensions = {row.image_id: (int(row.actual_width), int(row.actual_height)) for row in inventory.itertuples(index=False)
                         if pd.notna(row.actual_width) and pd.notna(row.actual_height)}
    validation = _validate_annotations(annotations, image_map, categories, actual_dimensions)
    annotation_counts = validation.groupby("image_id").size().to_dict()
    inventory["annotation_count"] = inventory["image_id"].map(annotation_counts).fillna(0).astype(int)
    category_distribution = pd.DataFrame([{"category_id": category_id, "category_name": name,
        "annotation_count": int((validation["category_id"] == category_id).sum()),
        "valid_annotation_count": int(((validation["category_id"] == category_id) & validation["is_valid"]).sum())}
        for category_id, name in categories.items()]).sort_values("annotation_count", ascending=False)
    missing = inventory[inventory["is_missing"]].copy(); without = inventory[inventory["annotation_count"] == 0].copy()
    invalid_errors = validation.loc[~validation["is_valid"], "validation_errors"].str.split("|").explode().value_counts().to_dict()
    summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "dataset_dir": str(cfg.dataset_dir),
        "coco_structure": {"valid": True, "required_keys": ["images", "annotations", "categories"], "optional_keys_present": sorted(set(coco) - {"images", "annotations", "categories"})},
        "counts": {"images_declared": len(images), "annotations_declared": len(annotations), "categories_declared": len(categories_raw)},
        "validation": {"missing_image_files": int(len(missing)), "corrupt_image_files": int(inventory["is_corrupt"].sum()), "images_without_annotations": int(len(without)),
            "valid_annotations": int(validation["is_valid"].sum()), "invalid_annotations": int((~validation["is_valid"]).sum()),
            "duplicate_image_ids": int(len(images) - len(set(item.get("id") for item in images))), "duplicate_image_filenames": int(len(images) - len(set(item.get("file_name") for item in images))),
            "duplicate_annotation_ids": int(len(annotations) - len(set(item.get("id") for item in annotations))), "invalid_category_ids": int(invalid_errors.get("invalid_category_id", 0)),
            "invalid_bbox_format": int(invalid_errors.get("invalid_bbox_format", 0)), "nonpositive_bbox_dimensions": int(invalid_errors.get("nonpositive_bbox_dimensions", 0)),
            "bbox_outside_coco_boundaries": int(invalid_errors.get("bbox_outside_coco_boundaries", 0)), "bbox_outside_actual_image_boundaries": int(invalid_errors.get("bbox_outside_actual_image_boundaries", 0)), "unknown_image_ids": int(invalid_errors.get("unknown_image_id", 0)),
            "dimension_mismatches": int((~inventory["is_missing"] & ~inventory["is_corrupt"] & ~inventory["dimensions_match_coco"]).sum()),
            "raw_dimension_mismatches": int((~inventory["is_missing"] & ~inventory["is_corrupt"] & ((inventory["raw_width"] != inventory["coco_width"]) | (inventory["raw_height"] != inventory["coco_height"]))).sum()),
            "error_counts": {str(k): int(v) for k,v in invalid_errors.items()}},
        "image_dimensions": {"width_min": int(inventory["actual_width"].min()) if inventory["actual_width"].notna().any() else None, "width_max": int(inventory["actual_width"].max()) if inventory["actual_width"].notna().any() else None,
            "height_min": int(inventory["actual_height"].min()) if inventory["actual_height"].notna().any() else None, "height_max": int(inventory["actual_height"].max()) if inventory["actual_height"].notna().any() else None}}
    inventory.to_csv(cfg.output_dir / "image_inventory.csv", index=False); validation.to_csv(cfg.output_dir / "annotation_validation.csv", index=False)
    missing.to_csv(cfg.output_dir / "missing_images.csv", index=False); without.to_csv(cfg.output_dir / "images_without_annotations.csv", index=False)
    category_distribution.to_csv(cfg.output_dir / "category_distribution.csv", index=False)
    (cfg.output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8"); _write_report(summary, cfg.output_dir / "detection_audit_report.md")
    save_audit_visualizations(category_distribution, inventory, validation, data_dir, cfg.output_dir, cfg.annotated_samples)
    return summary


if __name__ == "__main__":
    result = run_detection_dataset_audit()
    print(json.dumps(result["counts"] | result["validation"], indent=2))
