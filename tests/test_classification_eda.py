"""Unit tests for Phase 2 classification EDA module."""

from pathlib import Path

import numpy as np
from PIL import Image

from src.classification.dataset_audit import AuditConfig, run_dataset_audit
from src.classification.eda import EDAConfig, run_classification_eda


def _save_img(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path, format="PNG")


def test_classification_eda_refines_duplicates_and_builds_clusters(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    audit_dir = tmp_path / "audit"
    eda_dir = tmp_path / "eda"
    viz_dir = tmp_path / "viz"

    rng = np.random.default_rng(7)
    base = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
    # Near-duplicate (tiny 1-pixel change -> high cosine, tiny MAE)
    near = base.copy()
    near[0, 0] = [0, 0, 0]
    # Pure white background with dark vertical bar vs blue vertical bar (same grayscale dHash pattern, different color)
    white_bar_a = np.full((64, 64, 3), 255, dtype=np.uint8)
    white_bar_a[:, 26:38] = [0, 180, 0]
    white_bar_b = np.full((64, 64, 3), 255, dtype=np.uint8)
    white_bar_b[:, 26:38] = [200, 30, 0]

    _save_img(dataset_dir / "green-glass" / "g1.png", base)
    _save_img(dataset_dir / "green-glass" / "g1_near.png", near)
    _save_img(dataset_dir / "green-glass" / "g_bar.png", white_bar_a)
    _save_img(dataset_dir / "battery" / "b_bar.png", white_bar_b)

    run_dataset_audit(
        AuditConfig(
            dataset_dir=dataset_dir,
            output_dir=audit_dir,
            viz_dir=viz_dir,
            near_dup_max_distance=4,
            samples_per_class=1,
        )
    )
    summary = run_classification_eda(
        EDAConfig(
            dataset_dir=dataset_dir,
            audit_dir=audit_dir,
            output_dir=eda_dir,
            viz_dir=viz_dir,
            max_workers=2,
        )
    )

    assert summary["total_valid_images"] == 4
    dup = summary["duplicate_refinement"]
    # g1 and g1_near must be verified; white_bar_a vs white_bar_b should be filtered out by color MAE/cosine
    assert dup["verified_near_dup_pairs"] == 1
    assert dup["total_clusters"] == 3
    assert dup["multi_image_clusters"] == 1
    assert (eda_dir / "eda_image_metrics.csv").exists()
    assert (eda_dir / "verified_near_duplicates.csv").exists()
    assert (eda_dir / "leakage_clusters.csv").exists()
    assert (eda_dir / "eda_report.md").exists()
    assert (viz_dir / "02_per_class_dimensions_and_bias.png").exists()
    assert (viz_dir / "02_color_and_background_analysis.png").exists()
    assert (viz_dir / "02_duplicate_and_leakage_analysis.png").exists()
    assert (viz_dir / "02_interclass_visual_comparison.png").exists()
