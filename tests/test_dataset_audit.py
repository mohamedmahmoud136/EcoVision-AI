"""Unit tests for Phase 1 classification dataset audit."""

from pathlib import Path

import numpy as np
from PIL import Image

from src.classification.dataset_audit import AuditConfig, run_dataset_audit


def _save_synthetic_image(path: Path, arr: np.ndarray, fmt: str = "JPEG", **save_kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path, format=fmt, **save_kwargs)


def test_dataset_audit_detects_corruption_duplicates_and_imbalance(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    output_dir = tmp_path / "audit"
    viz_dir = tmp_path / "viz"

    rng = np.random.default_rng(123)
    img_a = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    img_b = rng.integers(0, 255, size=(80, 60, 3), dtype=np.uint8)

    # Class 1: plastic (3 valid + 1 exact byte dup + 1 near dup + 1 corrupt + 1 unusual)
    p1 = dataset_dir / "plastic" / "p1.png"
    _save_synthetic_image(p1, img_a, fmt="PNG")
    # Exact byte duplicate inside plastic
    p1_dup = dataset_dir / "plastic" / "p1_copy.png"
    p1_dup.write_bytes(p1.read_bytes())
    # Near-duplicate (tiny 1-pixel perturbation)
    img_a_near = img_a.copy()
    img_a_near[0, 0] = [0, 0, 0]
    _save_synthetic_image(dataset_dir / "plastic" / "p1_near.png", img_a_near, fmt="PNG")
    # Distinct image
    _save_synthetic_image(dataset_dir / "plastic" / "p2.png", img_b, fmt="PNG")
    # Corrupted image
    (dataset_dir / "plastic" / "bad.jpg").write_bytes(b"not-a-real-jpeg")
    # Unusual non-image file
    (dataset_dir / "plastic" / "notes.txt").write_text("stray file", encoding="utf-8")

    # Class 2: metal (1 exact cross-class copy of p1 + 1 zero-byte)
    p1_cross = dataset_dir / "metal" / "m_dup.png"
    p1_cross.parent.mkdir(parents=True, exist_ok=True)
    p1_cross.write_bytes(p1.read_bytes())
    (dataset_dir / "metal" / "empty.jpg").write_bytes(b"")

    cfg = AuditConfig(
        dataset_dir=dataset_dir,
        output_dir=output_dir,
        viz_dir=viz_dir,
        near_dup_max_distance=4,
        samples_per_class=2,
    )
    summary = run_dataset_audit(cfg)

    assert summary["total_files_scanned"] == 8
    assert summary["imbalance"]["num_classes"] == 2
    assert summary["integrity"]["valid_images"] == 5
    # bad.jpg, notes.txt (PIL fails), and empty.jpg -> 3 corrupt/unreadable
    assert summary["integrity"]["corrupt_images"] == 3
    assert summary["integrity"]["zero_byte_files"] == 1
    assert len(summary["structure"]["unusual_files"]) == 1

    # Exact byte duplicates: p1, p1_copy, m_dup -> 1 group of 3 files, cross-class = 1
    assert summary["duplicates"]["exact_byte"]["group_count"] == 1
    assert summary["duplicates"]["exact_byte"]["total_files_in_groups"] == 3
    assert summary["duplicates"]["exact_byte"]["cross_class_groups"] == 1

    # Near duplicates: p1_near matches p1, p1_copy, and m_dup
    assert summary["duplicates"]["near_dhash"]["pair_count"] >= 1
    assert summary["duplicates"]["near_dhash"]["cross_class_pairs"] >= 1

    # All expected output files created
    assert (output_dir / "dataset_inventory.csv").exists()
    assert (output_dir / "dataset_summary.json").exists()
    assert (output_dir / "dataset_audit_report.md").exists()
    assert (viz_dir / "01_class_distribution.png").exists()
    assert (viz_dir / "01_image_dimensions_analysis.png").exists()
    assert (viz_dir / "01_representative_samples.png").exists()
    assert (viz_dir / "01_duplicate_examples.png").exists()
