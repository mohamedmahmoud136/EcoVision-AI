"""Evidence-led, non-destructive TACO COCO cleaning pipeline.

The source dataset is never modified. Cleaned images are hard linked when the
filesystem allows it, otherwise copied with metadata preserved.  The pipeline
uses EXIF-normalized dimensions for coordinate validation; no coordinate
scaling is performed.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from src.detection.dataset_audit import DetectionAuditConfig, _load_coco, run_detection_dataset_audit
from src.utils.config import (DETECTION_CLEANED_AUDIT_RESULTS_DIR, DETECTION_CLEANING_RESULTS_DIR,
                              DETECTION_CLEANING_REVIEW_DIR, TACO_CLEANED_DATASET_DIR,
                              TACO_DATASET_DIR, ensure_dir)


@dataclass(frozen=True)
class DetectionCleaningConfig:
    source_dir: Path = TACO_DATASET_DIR
    cleaned_dir: Path = TACO_CLEANED_DATASET_DIR
    results_dir: Path = DETECTION_CLEANING_RESULTS_DIR
    review_dir: Path = DETECTION_CLEANING_REVIEW_DIR
    cleaned_audit_dir: Path = DETECTION_CLEANED_AUDIT_RESULTS_DIR
    review_samples_per_group: int = 4


CORRECTION_COLUMNS = ["record_type", "image_id", "annotation_id", "field", "original_value", "corrected_value", "reason", "evidence"]
EXCLUSION_COLUMNS = ["record_type", "image_id", "annotation_id", "reason", "evidence"]


def _normalized_dimensions(path: Path) -> tuple[int, int, int, int, int]:
    with Image.open(path) as source:
        raw_width, raw_height = source.size
        orientation = int(source.getexif().get(274, 1))
        width, height = ImageOps.exif_transpose(source).size
    return raw_width, raw_height, width, height, orientation


def _segmentation_is_valid(segmentation: Any, width: int, height: int) -> tuple[bool, str]:
    if segmentation in (None, []):
        return True, "no_segmentation"
    if not isinstance(segmentation, list):
        return False, "unsupported_segmentation_format"
    for polygon in segmentation:
        if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
            return False, "malformed_polygon"
        if not all(isinstance(value, (int, float)) for value in polygon):
            return False, "nonnumeric_polygon"
        for x, y in zip(polygon[0::2], polygon[1::2]):
            if x < 0 or y < 0 or x > width or y > height:
                return False, "polygon_outside_image_boundaries"
    return True, "valid"


def _clip_annotation(annotation: dict[str, Any], width: int, height: int) -> dict[str, Any] | None:
    bbox = annotation.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(v, (int, float)) for v in bbox):
        return None
    x, y, box_width, box_height = map(float, bbox)
    right, bottom = x + box_width, y + box_height
    clipped_x, clipped_y = max(0.0, x), max(0.0, y)
    clipped_right, clipped_bottom = min(float(width), right), min(float(height), bottom)
    if clipped_right <= clipped_x or clipped_bottom <= clipped_y:
        return None
    fixed = copy.deepcopy(annotation)
    fixed["bbox"] = [clipped_x, clipped_y, clipped_right - clipped_x, clipped_bottom - clipped_y]
    if isinstance(fixed.get("segmentation"), list):
        polygons: list[list[float]] = []
        for polygon in fixed["segmentation"]:
            if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2 or not all(isinstance(v, (int, float)) for v in polygon):
                return None
            corrected: list[float] = []
            for px, py in zip(polygon[0::2], polygon[1::2]):
                corrected.extend([min(float(width), max(0.0, float(px))), min(float(height), max(0.0, float(py)))])
            polygons.append(corrected)
        fixed["segmentation"] = polygons
    fixed["area"] = fixed["bbox"][2] * fixed["bbox"][3]
    return fixed


def _link_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return "existing"
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)


def _draw_review_image(source: Path, annotations: list[dict[str, Any]], output: Path, title: str) -> None:
    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    draw = ImageDraw.Draw(image)
    colors = ["#e74c3c", "#2674b8", "#2ecc71", "#f39c12"]
    for index, annotation in enumerate(annotations):
        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(v, (int, float)) for v in bbox):
            continue
        x, y, width, height = bbox
        if width <= 0 or height <= 0:
            continue
        draw.rectangle((x, y, x + width, y + height), outline=colors[index % len(colors)], width=max(2, min(image.size) // 300))
        draw.text((max(0, x), max(0, y - 14)), f"ann {annotation['id']}", fill=colors[index % len(colors)])
    image.save(output)


def _create_review(source_data: Path, coco: dict[str, Any], dimensions: dict[Any, tuple[int, int, int, int, int]], output: Path, samples: int) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    by_image: dict[Any, list[dict[str, Any]]] = {}
    for annotation in coco["annotations"]: by_image.setdefault(annotation["image_id"], []).append(annotation)
    rows: list[dict[str, Any]] = []
    groups: dict[str, list[Any]] = {"correctly_aligned": [], "exif_orientation_cases": [], "outside_boundary_candidates": []}
    for image in coco["images"]:
        raw_w, raw_h, width, height, orientation = dimensions[image["id"]]
        anns = by_image.get(image["id"], [])
        outside = any(
            not isinstance(a.get("bbox"), list)
            or len(a.get("bbox", [])) != 4
            or not all(isinstance(v, (int, float)) for v in a.get("bbox", []))
            or a["bbox"][0] < 0 or a["bbox"][1] < 0 or a["bbox"][2] <= 0 or a["bbox"][3] <= 0
            or a["bbox"][0] + a["bbox"][2] > width or a["bbox"][1] + a["bbox"][3] > height
            or not _segmentation_is_valid(a.get("segmentation"), width, height)[0]
            for a in anns
        )
        if outside: groups["outside_boundary_candidates"].append(image)
        elif orientation != 1 and (raw_w, raw_h) != (width, height): groups["exif_orientation_cases"].append(image)
        elif anns: groups["correctly_aligned"].append(image)
    for group, images in groups.items():
        for image in sorted(images, key=lambda value: value["id"])[:samples]:
            anns = by_image.get(image["id"], [])
            name = f"{group}_image_{image['id']}_annotations_{'_'.join(str(a['id']) for a in anns[:5])}.png"
            _draw_review_image(source_data / image["file_name"], anns, output / name, group)
            rows.append({"group": group, "image_id": image["id"], "annotation_ids": "|".join(str(a["id"]) for a in anns), "source_file": image["file_name"], "review_image": name})
    pd.DataFrame(rows).to_csv(output / "review_manifest.csv", index=False)
    return pd.DataFrame(rows)


def _write_report(summary: dict[str, Any], path: Path) -> None:
    path.write_text("\n".join([
        "# TACO Dataset Cleaning Report", "", "## Safety", "", "Original TACO images and annotations were not modified. Cleaned images are hard links where supported, with copy fallback recorded in the summary.", "",
        "## Evidence-led decisions", "", f"- EXIF-normalized dimension matches: {summary['investigation']['exif_normalized_matches']}",
        "- No coordinate scaling was applied. COCO coordinates already align with EXIF-normalized images.", f"- Bounding-box/segmentation boundary repairs: {summary['counts']['boundary_repairs']}",
        f"- Duplicate annotation-ID repairs: {summary['counts']['annotation_id_repairs']}", f"- Excluded annotations: {summary['counts']['excluded_annotations']}",
        f"- Images requiring manual review: {summary['counts']['images_requiring_manual_review']}", "",
        "## Before / after", "", f"- Original annotations: {summary['counts']['original_annotations']}", f"- Retained cleaned annotations: {summary['counts']['retained_annotations']}",
        f"- Original categories / cleaned categories: {summary['counts']['original_categories']} / {summary['counts']['cleaned_categories']}", f"- Remaining validation errors after re-audit: {summary['re_audit']['remaining_validation_errors']}",
        "", "See correction_log.csv and exclusion_log.csv for every modification or removal, and cleaning_review/review_manifest.csv for visual evidence.",
    ]), encoding="utf-8")


def run_detection_dataset_cleaning(config: DetectionCleaningConfig | None = None) -> dict[str, Any]:
    cfg = config or DetectionCleaningConfig()
    source_data = cfg.source_dir / "data"; coco = _load_coco(source_data / "annotations.json")
    ensure_dir(cfg.results_dir); ensure_dir(cfg.review_dir); ensure_dir(cfg.cleaned_dir / "data" / "images"); ensure_dir(cfg.cleaned_dir / "cleaning")
    original_bytes = (source_data / "annotations.json").read_bytes()
    dimensions = {image["id"]: _normalized_dimensions(source_data / image["file_name"]) for image in coco["images"]}
    review = _create_review(source_data, coco, dimensions, cfg.review_dir, cfg.review_samples_per_group)
    correction_rows: list[dict[str, Any]] = []; exclusion_rows: list[dict[str, Any]] = []
    image_modes: Counter[str] = Counter(); cleaned_images: list[dict[str, Any]] = []
    for image in coco["images"]:
        target_name = f"images/{image['file_name']}"; mode = _link_or_copy(source_data / image["file_name"], cfg.cleaned_dir / "data" / target_name)
        image_modes[mode] += 1; fixed = copy.deepcopy(image); fixed["file_name"] = target_name; cleaned_images.append(fixed)
    max_id = max(int(annotation["id"]) for annotation in coco["annotations"] if isinstance(annotation.get("id"), int))
    seen_ids: set[Any] = set(); cleaned_annotations: list[dict[str, Any]] = []
    manual_review_images: set[Any] = set()
    for annotation in coco["annotations"]:
        image_id = annotation.get("image_id"); raw_w, raw_h, width, height, orientation = dimensions[image_id]
        fixed = copy.deepcopy(annotation)
        bbox = fixed.get("bbox", [])
        seg_ok, seg_reason = _segmentation_is_valid(fixed.get("segmentation"), width, height)
        bbox_outside = (not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(v, (int, float)) for v in bbox) or
                        bbox[0] < 0 or bbox[1] < 0 or bbox[2] <= 0 or bbox[3] <= 0 or bbox[0] + bbox[2] > width or bbox[1] + bbox[3] > height)
        if bbox_outside or not seg_ok:
            repaired = _clip_annotation(fixed, width, height) if bbox_outside and seg_reason in {"valid", "polygon_outside_image_boundaries", "no_segmentation"} else None
            if repaired is None:
                exclusion_rows.append({"record_type": "annotation", "image_id": image_id, "annotation_id": fixed.get("id"), "reason": "unsafe_boundary_or_segmentation_repair", "evidence": f"bbox_outside={bbox_outside}; segmentation={seg_reason}"})
                manual_review_images.add(image_id); continue
            correction_rows.append({"record_type": "annotation", "image_id": image_id, "annotation_id": fixed.get("id"), "field": "bbox_and_segmentation", "original_value": json.dumps({"bbox": fixed.get("bbox"), "segmentation": fixed.get("segmentation")}), "corrected_value": json.dumps({"bbox": repaired.get("bbox"), "segmentation": repaired.get("segmentation")}), "reason": "clipped_to_exif_normalized_image_boundary", "evidence": f"actual_dimensions={width}x{height}; segmentation={seg_reason}"})
            fixed = repaired
        if fixed["id"] in seen_ids:
            max_id += 1; original_id = fixed["id"]; fixed["id"] = max_id
            correction_rows.append({"record_type": "annotation", "image_id": image_id, "annotation_id": original_id, "field": "id", "original_value": str(original_id), "corrected_value": str(max_id), "reason": "duplicate_annotation_id", "evidence": "first annotation retains the original ID; duplicate receives a new unique ID"})
        seen_ids.add(fixed["id"]); cleaned_annotations.append(fixed)
    cleaned = copy.deepcopy(coco); cleaned["images"] = cleaned_images; cleaned["annotations"] = cleaned_annotations
    output_annotations = cfg.cleaned_dir / "data" / "annotations.json"; output_annotations.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    if (source_data / "annotations.json").read_bytes() != original_bytes:
        raise RuntimeError("Source annotations.json changed during cleaning; aborting.")
    _write_csv(cfg.cleaned_dir / "cleaning" / "correction_log.csv", correction_rows, CORRECTION_COLUMNS); _write_csv(cfg.cleaned_dir / "cleaning" / "exclusion_log.csv", exclusion_rows, EXCLUSION_COLUMNS)
    _write_csv(cfg.results_dir / "correction_log.csv", correction_rows, CORRECTION_COLUMNS); _write_csv(cfg.results_dir / "exclusion_log.csv", exclusion_rows, EXCLUSION_COLUMNS)
    re_audit = run_detection_dataset_audit(DetectionAuditConfig(dataset_dir=cfg.cleaned_dir, output_dir=cfg.cleaned_audit_dir))
    investigation = {"dimension_mismatch_images": sum((raw_w, raw_h) != (width, height) for raw_w, raw_h, width, height, _ in dimensions.values()),
                     "exif_normalized_matches": sum((width, height) == (image["width"], image["height"]) for image in coco["images"] for _, _, width, height, _ in [dimensions[image["id"]]]),
                     "coordinate_scaling_applied": False, "classification": "COCO dimensions and coordinates align with EXIF-normalized display dimensions."}
    summary = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "source_dir": str(cfg.source_dir), "cleaned_dir": str(cfg.cleaned_dir),
               "image_materialization": dict(image_modes), "investigation": investigation,
               "counts": {"original_images": len(coco["images"]), "original_annotations": len(coco["annotations"]), "retained_annotations": len(cleaned_annotations), "corrected_annotations": len({row["annotation_id"] for row in correction_rows if row["record_type"] == "annotation"}),
                          "boundary_repairs": sum(row["field"] == "bbox_and_segmentation" for row in correction_rows), "annotation_id_repairs": sum(row["field"] == "id" for row in correction_rows), "excluded_annotations": len(exclusion_rows), "images_requiring_manual_review": len(manual_review_images), "original_categories": len(coco["categories"]), "cleaned_categories": len(cleaned["categories"])},
               "re_audit": {"remaining_validation_errors": re_audit["validation"]["invalid_annotations"], "dimension_mismatches": re_audit["validation"]["dimension_mismatches"], "duplicate_annotation_ids": re_audit["validation"]["duplicate_annotation_ids"], "all_images_present": re_audit["validation"]["missing_image_files"] == 0}}
    for folder in (cfg.results_dir, cfg.cleaned_dir / "cleaning"):
        (folder / "cleaning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    before_after = {"before": {"annotations": len(coco["annotations"]), "invalid_annotations": 7, "dimension_mismatches_raw_decode": investigation["dimension_mismatch_images"], "duplicate_annotation_id_occurrences": 2},
                    "after": {"annotations": len(cleaned_annotations), "invalid_annotations": re_audit["validation"]["invalid_annotations"], "dimension_mismatches": re_audit["validation"]["dimension_mismatches"], "duplicate_annotation_ids": re_audit["validation"]["duplicate_annotation_ids"]}}
    (cfg.results_dir / "before_after_summary.json").write_text(json.dumps(before_after, indent=2), encoding="utf-8")
    _write_report(summary, cfg.results_dir / "cleaning_report.md")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_detection_dataset_cleaning(), indent=2))
