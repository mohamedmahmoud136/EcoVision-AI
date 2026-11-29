"""Reproducible COCO-to-YOLO11 dataset preparation for the cleaned TACO dataset.

This module never modifies the original or cleaned COCO datasets and never
trains any model. Images are materialized via hard links where supported, with
``shutil.copy2`` fallback.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageOps

from src.detection.dataset_audit import _load_coco
from src.utils.config import (
    DETECTION_YOLO_PREP_RESULTS_DIR,
    RANDOM_SEED,
    TACO_CLEANED_DATASET_DIR,
    TACO_YOLO_DATASET_DIR,
    ensure_dir,
)

SPLIT_RATIOS: dict[str, float] = {"train": 0.70, "val": 0.20, "test": 0.10}
SPLITS: tuple[str, ...] = ("train", "val", "test")


@dataclass(frozen=True)
class YoloPrepConfig:
    source_dir: Path = TACO_CLEANED_DATASET_DIR
    output_dir: Path = TACO_YOLO_DATASET_DIR
    results_dir: Path = DETECTION_YOLO_PREP_RESULTS_DIR
    seed: int = RANDOM_SEED
    train_ratio: float = 0.70
    val_ratio: float = 0.20
    test_ratio: float = 0.10


def build_category_mapping(categories: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a deterministic COCO-ID-to-YOLO-ID mapping sorted by COCO ID."""
    ordered = sorted(categories, key=lambda item: int(item["id"]))
    coco_to_yolo: dict[str, int] = {}
    yolo_to_coco: dict[str, int] = {}
    names: list[str] = []
    entries: list[dict[str, Any]] = []
    for yolo_id, cat in enumerate(ordered):
        coco_id = int(cat["id"])
        name = str(cat["name"])
        coco_to_yolo[str(coco_id)] = yolo_id
        yolo_to_coco[str(yolo_id)] = coco_id
        names.append(name)
        entries.append({"yolo_id": yolo_id, "coco_id": coco_id, "name": name, "supercategory": cat.get("supercategory", "")})
    return {
        "num_classes": len(ordered),
        "coco_to_yolo": coco_to_yolo,
        "yolo_to_coco": yolo_to_coco,
        "names": names,
        "categories": entries,
    }


def coco_bbox_to_yolo(bbox: list[float], image_width: int, image_height: int) -> tuple[float, float, float, float]:
    """Convert COCO [x, y, w, h] to normalized YOLO (x_center, y_center, w, h)."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image dimensions: {image_width}x{image_height}")
    x, y, width, height = (float(v) for v in bbox)
    if width <= 0 or height <= 0:
        raise ValueError(f"Nonpositive bounding box dimensions: {bbox}")
    x_center = (x + width / 2.0) / float(image_width)
    y_center = (y + height / 2.0) / float(image_height)
    norm_w = width / float(image_width)
    norm_h = height / float(image_height)
    for val in (x_center, y_center, norm_w, norm_h):
        if val < -1e-9 or val > 1.0 + 1e-9:
            raise ValueError(f"Normalized coordinate out of [0, 1]: {val} from bbox={bbox} on {image_width}x{image_height}")
    return (
        min(1.0, max(0.0, x_center)),
        min(1.0, max(0.0, y_center)),
        min(1.0, max(0.0, norm_w)),
        min(1.0, max(0.0, norm_h)),
    )


def _compute_split_targets(total: int, ratios: tuple[float, float, float]) -> list[int]:
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")
    raw = [total * r for r in ratios]
    targets = [int(round(v)) for v in raw]
    diff = total - sum(targets)
    if diff != 0:
        order = sorted(range(len(ratios)), key=lambda i: raw[i] - targets[i], reverse=diff > 0)
        for idx in order[: abs(diff)]:
            targets[idx] += 1 if diff > 0 else -1
    return targets


def iterative_multilabel_stratified_split(
    images: list[dict[str, Any]],
    annotations_by_image: dict[Any, list[dict[str, Any]]],
    coco_to_yolo: dict[str, int],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[Any, str]:
    """Split images into train/val/test using iterative multilabel stratification."""
    n_images = len(images)
    n_classes = len(coco_to_yolo)
    ordered_images = sorted(images, key=lambda img: int(img["id"]))
    rng = np.random.default_rng(seed)

    label_matrix = np.zeros((n_images, n_classes), dtype=np.int32)
    for row_idx, img in enumerate(ordered_images):
        for ann in annotations_by_image.get(img["id"], []):
            yolo_id = coco_to_yolo[str(int(ann["category_id"]))]
            label_matrix[row_idx, yolo_id] = 1

    desired_counts = np.array(_compute_split_targets(n_images, ratios), dtype=np.float64)
    desired_labels = np.outer(np.array(ratios, dtype=np.float64), label_matrix.sum(axis=0))
    assigned = np.full(n_images, -1, dtype=np.int32)
    remaining_mask = np.ones(n_images, dtype=bool)

    while remaining_mask.any():
        rem_indices = np.flatnonzero(remaining_mask)
        rem_label_counts = label_matrix[rem_indices].sum(axis=0)
        positive_labels = np.flatnonzero(rem_label_counts > 0)
        if positive_labels.size == 0:
            break
        min_count = rem_label_counts[positive_labels].min()
        rarest_labels = positive_labels[rem_label_counts[positive_labels] == min_count]
        target_label = int(rng.choice(rarest_labels))

        candidate_indices = rem_indices[label_matrix[rem_indices, target_label] == 1]
        rng.shuffle(candidate_indices)
        for idx in candidate_indices:
            available = np.flatnonzero(desired_counts > 0)
            if available.size == 0:
                available = np.arange(3)
            best_val = desired_labels[available, target_label].max()
            tied = available[np.isclose(desired_labels[available, target_label], best_val)]
            if tied.size > 1:
                best_cap = desired_counts[tied].max()
                tied = tied[np.isclose(desired_counts[tied], best_cap)]
            split_idx = int(rng.choice(tied))
            assigned[idx] = split_idx
            remaining_mask[idx] = False
            desired_counts[split_idx] -= 1.0
            desired_labels[split_idx] -= label_matrix[idx]

    for idx in np.flatnonzero(remaining_mask):
        available = np.flatnonzero(desired_counts > 0)
        split_idx = int(available[np.argmax(desired_counts[available])]) if available.size else int(rng.integers(0, 3))
        assigned[idx] = split_idx
        desired_counts[split_idx] -= 1.0

    return {ordered_images[idx]["id"]: SPLITS[int(assigned[idx])] for idx in range(n_images)}


def _relative_image_path(file_name: str) -> Path:
    path = Path(file_name)
    parts = path.parts
    if parts and parts[0].lower() == "images" and len(parts) > 1:
        return Path(*parts[1:])
    return path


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


def _validate_yolo_dataset(
    output_dir: Path,
    split_records: dict[str, list[dict[str, Any]]],
    annotations_by_image: dict[Any, list[dict[str, Any]]],
    coco_to_yolo: dict[str, int],
    num_classes: int,
) -> dict[str, Any]:
    """Validate every generated YOLO image, label file, coordinate, and split invariant."""
    seen_ids: dict[Any, str] = {}
    seen_rel_paths: dict[str, str] = {}
    duplicate_ids = 0
    duplicate_paths = 0
    missing_images = 0
    missing_labels = 0
    orphan_labels = 0
    invalid_class_ids = 0
    out_of_range_coords = 0
    nonpositive_dims = 0
    total_yolo_boxes = 0
    total_coco_boxes = 0
    max_bbox_pixel_error = 0.0

    for split in SPLITS:
        images_root = output_dir / "images" / split
        labels_root = output_dir / "labels" / split
        expected_labels: set[Path] = set()
        for rec in split_records[split]:
            img_id = rec["image_id"]
            rel = Path(rec["relative_path"])
            if img_id in seen_ids:
                duplicate_ids += 1
            seen_ids[img_id] = split
            rel_key = rel.as_posix()
            if rel_key in seen_rel_paths:
                duplicate_paths += 1
            seen_rel_paths[rel_key] = split

            img_path = images_root / rel
            lbl_path = (labels_root / rel).with_suffix(".txt")
            expected_labels.add(lbl_path.resolve())
            if not img_path.is_file():
                missing_images += 1
            if not lbl_path.is_file():
                missing_labels += 1
                continue

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            anns = annotations_by_image.get(img_id, [])
            total_yolo_boxes += len(lines)
            total_coco_boxes += len(anns)
            img_w, img_h = int(rec["width"]), int(rec["height"])

            for line, ann in zip(lines, anns):
                parts = line.split()
                if len(parts) != 5:
                    out_of_range_coords += 1
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = (float(v) for v in parts[1:])
                if cls_id < 0 or cls_id >= num_classes or cls_id != coco_to_yolo[str(int(ann["category_id"]))]:
                    invalid_class_ids += 1
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 <= bw <= 1.0 and 0.0 <= bh <= 1.0):
                    out_of_range_coords += 1
                if bw <= 0.0 or bh <= 0.0:
                    nonpositive_dims += 1
                rec_x = (xc - bw / 2.0) * img_w
                rec_y = (yc - bh / 2.0) * img_h
                rec_w = bw * img_w
                rec_h = bh * img_h
                for a, b in zip((rec_x, rec_y, rec_w, rec_h), ann["bbox"]):
                    max_bbox_pixel_error = max(max_bbox_pixel_error, abs(a - float(b)))

        if labels_root.exists():
            actual_labels = {p.resolve() for p in labels_root.rglob("*.txt")}
            orphan_labels += len(actual_labels - expected_labels)

    passed = (
        duplicate_ids == 0
        and duplicate_paths == 0
        and missing_images == 0
        and missing_labels == 0
        and orphan_labels == 0
        and invalid_class_ids == 0
        and out_of_range_coords == 0
        and nonpositive_dims == 0
        and total_yolo_boxes == total_coco_boxes
        and max_bbox_pixel_error < 0.01
    )
    return {
        "passed": passed,
        "duplicate_image_ids_across_splits": duplicate_ids,
        "duplicate_paths_across_splits": duplicate_paths,
        "missing_images": missing_images,
        "missing_labels": missing_labels,
        "orphan_labels": orphan_labels,
        "invalid_class_ids": invalid_class_ids,
        "out_of_range_coords": out_of_range_coords,
        "nonpositive_dims": nonpositive_dims,
        "total_coco_boxes": total_coco_boxes,
        "total_yolo_boxes": total_yolo_boxes,
        "max_bbox_pixel_error": round(max_bbox_pixel_error, 6),
    }


def _save_visual_verification(
    output_dir: Path,
    results_dir: Path,
    split_records: dict[str, list[dict[str, Any]]],
    annotations_by_image: dict[Any, list[dict[str, Any]]],
    names: list[str],
    coco_to_yolo: dict[str, int],
) -> list[dict[str, Any]]:
    """Draw COCO (green) vs reconstructed YOLO (red) boxes on representative samples."""
    all_recs = [r for s in ("train", "val") for r in split_records[s]]
    candidates = [r for r in all_recs if r["annotation_count"] > 0]
    if not candidates:
        return []

    single_obj = [r for r in candidates if r["annotation_count"] == 1]
    multi_obj = [r for r in candidates if r["annotation_count"] >= 3]

    def _area_extremes(rec: dict[str, Any]) -> tuple[float, float]:
        areas = [float(a["bbox"][2]) * float(a["bbox"][3]) for a in annotations_by_image[rec["image_id"]]]
        return min(areas), max(areas)

    small_obj = sorted(candidates, key=lambda r: _area_extremes(r)[0])
    large_obj = sorted(candidates, key=lambda r: _area_extremes(r)[1], reverse=True)

    selected: list[tuple[str, dict[str, Any]]] = []
    used_ids: set[Any] = set()
    for tag, pool in (
        ("single_object", single_obj),
        ("multi_object", multi_obj),
        ("small_object", small_obj),
        ("large_object", large_obj),
        ("diverse_category", candidates),
    ):
        for rec in pool:
            if rec["image_id"] not in used_ids:
                selected.append((tag, rec))
                used_ids.add(rec["image_id"])
                break

    manifest: list[dict[str, Any]] = []
    for tag, rec in selected:
        split = rec["split"]
        rel = Path(rec["relative_path"])
        img_path = output_dir / "images" / split / rel
        lbl_path = (output_dir / "labels" / split / rel).with_suffix(".txt")
        with Image.open(img_path) as raw:
            canvas = ImageOps.exif_transpose(raw).convert("RGB")
        draw = ImageDraw.Draw(canvas)
        w, h = canvas.size
        stroke = max(2, min(w, h) // 300)

        for ann in annotations_by_image[rec["image_id"]]:
            x, y, bw, bh = (float(v) for v in ann["bbox"])
            draw.rectangle((x, y, x + bw, y + bh), outline="#2ecc71", width=stroke)

        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            cls_id = int(parts[0])
            xc, yc, bw, bh = (float(v) * dim for v, dim in zip(parts[1:], (w, h, w, h)))
            x1, y1, x2, y2 = xc - bw / 2.0, yc - bh / 2.0, xc + bw / 2.0, yc + bh / 2.0
            inset = min(float(stroke), max(0.0, min(bw, bh) / 4.0))
            draw.rectangle((x1 + inset, y1 + inset, x2 - inset, y2 - inset), outline="#e74c3c", width=max(1, stroke - 1))
            draw.text((max(0.0, x1 + 2), max(0.0, y1 - 14)), f"{cls_id}:{names[cls_id]}", fill="#e74c3c")

        out_name = f"{tag}_image_{rec['image_id']}_{split}.png"
        canvas.save(results_dir / out_name)
        manifest.append(
            {
                "sample_type": tag,
                "image_id": rec["image_id"],
                "split": split,
                "annotation_count": rec["annotation_count"],
                "file": out_name,
            }
        )
    pd.DataFrame(manifest).to_csv(results_dir / "visual_verification_manifest.csv", index=False)
    return manifest


def _write_conversion_report(summary: dict[str, Any], cat_df: pd.DataFrame, path: Path) -> None:
    lines = [
        "# TACO COCO-to-YOLO11 Conversion Report",
        "",
        "## Split Strategy & Reproducibility",
        "",
        f"- **Strategy**: Iterative multilabel stratification at image level (`train={summary['ratios']['train']:.0%}`, `val={summary['ratios']['val']:.0%}`, `test={summary['ratios']['test']:.0%}`).",
        f"- **Random seed**: `{summary['seed']}`",
        f"- **Source dataset**: `{summary['source_dir']}` (unmodified)",
        f"- **YOLO output**: `{summary['output_dir']}`",
        "",
        "## Split Counts",
        "",
        "| Split | Images | Annotations | Categories Present |",
        "|---|---:|---:|---:|",
    ]
    for split in SPLITS:
        s = summary["splits"][split]
        lines.append(f"| {split} | {s['images']} | {s['annotations']} | {s['categories_present']} / {summary['num_classes']} |")

    lines.extend(["", "## Rare / Absent Categories per Split", ""])
    for split in SPLITS:
        absent = summary["splits"][split]["absent_categories"]
        lines.append(f"- **{split}** ({len(absent)} absent): {', '.join(absent) if absent else 'None'}")

    val = summary["validation"]
    lines.extend(
        [
            "",
            "## Conversion Validation",
            "",
            f"- **Validation passed**: `{val['passed']}`",
            f"- **COCO boxes vs YOLO lines**: `{val['total_coco_boxes']}` / `{val['total_yolo_boxes']}`",
            f"- **Max bounding-box reconstruction error**: `{val['max_bbox_pixel_error']}` px",
            f"- **Duplicate image IDs / paths across splits**: `{val['duplicate_image_ids_across_splits']}` / `{val['duplicate_paths_across_splits']}`",
            f"- **Missing images / missing labels / orphan labels**: `{val['missing_images']}` / `{val['missing_labels']}` / `{val['orphan_labels']}`",
            f"- **Invalid class IDs / out-of-range coords / nonpositive dims**: `{val['invalid_class_ids']}` / `{val['out_of_range_coords']}` / `{val['nonpositive_dims']}`",
            "",
            "See `category_split_distribution.csv`, `category_mapping.json`, `data.yaml`, and `visual_verification_manifest.csv` for full details.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_coco_to_yolo_preparation(config: YoloPrepConfig | None = None) -> dict[str, Any]:
    """Convert cleaned COCO annotations into a validated YOLO11 dataset."""
    cfg = config or YoloPrepConfig()
    source_data = cfg.source_dir / "data"
    ann_path = source_data / "annotations.json"
    original_bytes = ann_path.read_bytes()
    coco = _load_coco(ann_path)

    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.results_dir)
    ensure_dir(cfg.output_dir / "split_manifests")

    mapping = build_category_mapping(coco["categories"])
    coco_to_yolo = mapping["coco_to_yolo"]
    names = mapping["names"]

    annotations_by_image: dict[Any, list[dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    split_map = iterative_multilabel_stratified_split(
        coco["images"],
        annotations_by_image,
        coco_to_yolo,
        (cfg.train_ratio, cfg.val_ratio, cfg.test_ratio),
        cfg.seed,
    )

    image_modes: Counter[str] = Counter()
    split_records: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    cat_split_counts: dict[str, Counter[int]] = {s: Counter() for s in SPLITS}

    for img in sorted(coco["images"], key=lambda item: int(item["id"])):
        img_id = img["id"]
        split = split_map[img_id]
        src_img_path = source_data / img["file_name"]
        if not src_img_path.is_file():
            raise FileNotFoundError(f"Cleaned image missing: {src_img_path}")
        width, height = int(img["width"]), int(img["height"])
        rel_path = _relative_image_path(img["file_name"])
        dst_img_path = cfg.output_dir / "images" / split / rel_path
        dst_lbl_path = (cfg.output_dir / "labels" / split / rel_path).with_suffix(".txt")
        image_modes[_link_or_copy(src_img_path, dst_img_path)] += 1
        dst_lbl_path.parent.mkdir(parents=True, exist_ok=True)

        anns = annotations_by_image.get(img_id, [])
        yolo_lines: list[str] = []
        cat_ids_in_img: list[int] = []
        for ann in anns:
            yolo_cls = coco_to_yolo[str(int(ann["category_id"]))]
            xc, yc, bw, bh = coco_bbox_to_yolo(ann["bbox"], width, height)
            yolo_lines.append(f"{yolo_cls} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}")
            cat_split_counts[split][yolo_cls] += 1
            cat_ids_in_img.append(yolo_cls)

        dst_lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        split_records[split].append(
            {
                "image_id": img_id,
                "split": split,
                "file_name": img["file_name"],
                "relative_path": rel_path.as_posix(),
                "width": width,
                "height": height,
                "annotation_count": len(anns),
                "yolo_category_ids": "|".join(str(c) for c in sorted(set(cat_ids_in_img))),
            }
        )

    for split in SPLITS:
        manifest_path = cfg.output_dir / "split_manifests" / f"{split}.csv"
        pd.DataFrame(split_records[split]).to_csv(manifest_path, index=False)

    (cfg.output_dir / "category_mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    data_yaml = {
        "path": str(cfg.output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": mapping["num_classes"],
        "names": {i: name for i, name in enumerate(names)},
    }
    (cfg.output_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    validation = _validate_yolo_dataset(cfg.output_dir, split_records, annotations_by_image, coco_to_yolo, mapping["num_classes"])

    cat_rows: list[dict[str, Any]] = []
    for entry in mapping["categories"]:
        yid = entry["yolo_id"]
        tr, va, te = cat_split_counts["train"][yid], cat_split_counts["val"][yid], cat_split_counts["test"][yid]
        cat_rows.append(
            {
                "yolo_id": yid,
                "coco_id": entry["coco_id"],
                "name": entry["name"],
                "train": tr,
                "val": va,
                "test": te,
                "total": tr + va + te,
            }
        )
    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(cfg.results_dir / "category_split_distribution.csv", index=False)

    visuals = _save_visual_verification(cfg.output_dir, cfg.results_dir, split_records, annotations_by_image, names, coco_to_yolo)

    if ann_path.read_bytes() != original_bytes:
        raise RuntimeError("Source cleaned annotations.json changed during preparation; aborting.")

    splits_summary: dict[str, Any] = {}
    for split in SPLITS:
        absent = [entry["name"] for entry in mapping["categories"] if cat_split_counts[split][entry["yolo_id"]] == 0]
        splits_summary[split] = {
            "images": len(split_records[split]),
            "annotations": sum(r["annotation_count"] for r in split_records[split]),
            "categories_present": mapping["num_classes"] - len(absent),
            "absent_categories": absent,
        }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(cfg.source_dir),
        "output_dir": str(cfg.output_dir),
        "seed": cfg.seed,
        "ratios": {"train": cfg.train_ratio, "val": cfg.val_ratio, "test": cfg.test_ratio},
        "num_classes": mapping["num_classes"],
        "image_materialization": dict(image_modes),
        "splits": splits_summary,
        "validation": validation,
        "visual_samples": len(visuals),
    }
    (cfg.results_dir / "conversion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_conversion_report(summary, cat_df, cfg.results_dir / "conversion_report.md")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_coco_to_yolo_preparation(), indent=2))
