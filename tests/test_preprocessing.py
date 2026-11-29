"""Unit tests for Phase 3 preprocessing, splitting, and PyTorch dataset/dataloader."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.classification.dataset_audit import AuditConfig, run_dataset_audit
from src.classification.eda import EDAConfig, run_classification_eda
from src.classification.preprocessing import SplitConfig, run_preprocessing_split
from src.classification.datasets import DataConfig, WasteClassificationDataset, get_transforms, create_dataloaders


def _save_img(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path, format="PNG")


def _create_synthetic_dataset(dataset_dir: Path, n_per_class: int = 20, seed: int = 42) -> None:
    """Create a minimal synthetic dataset with 3 classes, some duplicates, and cross-class conflicts."""
    rng = np.random.default_rng(seed)
    classes = ["plastic", "metal", "glass"]
    for cls in classes:
        for i in range(n_per_class):
            img = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
            _save_img(dataset_dir / cls / f"{cls}_{i:03d}.png", img)

    # Add an exact intra-class duplicate in plastic
    src = (dataset_dir / "plastic" / "plastic_000.png").read_bytes()
    (dataset_dir / "plastic" / "plastic_dup.png").write_bytes(src)

    # Add a cross-class exact duplicate (plastic vs metal)
    src2 = (dataset_dir / "plastic" / "plastic_001.png").read_bytes()
    (dataset_dir / "metal" / "metal_cross.png").write_bytes(src2)


def test_full_preprocessing_and_dataloader_pipeline(tmp_path: Path) -> None:
    """End-to-end: audit -> eda -> split -> dataloader with no leakage."""
    dataset_dir = tmp_path / "dataset"
    audit_dir = tmp_path / "audit"
    eda_dir = tmp_path / "eda"
    viz_dir = tmp_path / "viz"
    splits_dir = tmp_path / "splits"

    _create_synthetic_dataset(dataset_dir, n_per_class=20)

    # Phase 1
    run_dataset_audit(AuditConfig(
        dataset_dir=dataset_dir, output_dir=audit_dir, viz_dir=viz_dir,
        near_dup_max_distance=4, samples_per_class=1,
    ))
    # Phase 2
    run_classification_eda(EDAConfig(
        dataset_dir=dataset_dir, audit_dir=audit_dir, output_dir=eda_dir,
        viz_dir=viz_dir, max_workers=2,
    ))
    # Phase 3
    result = run_preprocessing_split(SplitConfig(
        dataset_dir=dataset_dir, audit_dir=audit_dir, eda_dir=eda_dir,
        output_dir=splits_dir,
    ))

    # Check deduplication
    assert result["deduplication"]["intra_class_removed"] == 1  # plastic_dup
    assert result["deduplication"]["cross_class_excluded"] == 2  # plastic_001 + metal_cross

    # Check split files exist
    assert (splits_dir / "train.csv").exists()
    assert (splits_dir / "val.csv").exists()
    assert (splits_dir / "test.csv").exists()
    assert (splits_dir / "split_summary.json").exists()
    assert (splits_dir / "full_manifest.csv").exists()

    # Check leakage
    assert result["leakage_check"]["passed"], "Leakage detected between splits!"

    # Check all images accounted for
    total = sum(result["splits"][s]["total"] for s in ["train", "val", "test"])
    assert total == result["clean_images"]

    # Check class weights computed
    assert len(result["class_weights"]) == 3
    assert all(w > 0 for w in result["class_weights"].values())

    # Phase 3b: DataLoader
    data = create_dataloaders(DataConfig(
        dataset_dir=dataset_dir, splits_dir=splits_dir,
        batch_size=4, num_workers=0,
    ))

    assert data["num_classes"] == 3
    assert data["class_weights"].shape == (3,)
    assert data["split_sizes"]["train"] + data["split_sizes"]["val"] + data["split_sizes"]["test"] == total

    # Fetch one batch from train
    images, labels = next(iter(data["train_loader"]))
    assert images.shape == (min(4, data["split_sizes"]["train"]), 3, 224, 224)
    assert labels.dtype == torch.int64
    assert images.dtype == torch.float32

    # Fetch one batch from val
    images_v, labels_v = next(iter(data["val_loader"]))
    assert images_v.shape[1:] == (3, 224, 224)

    # Fetch one batch from test
    images_t, labels_t = next(iter(data["test_loader"]))
    assert images_t.shape[1:] == (3, 224, 224)


def test_transforms_are_deterministic_for_val_test() -> None:
    """Val/test transforms must produce identical output for the same input."""
    rng = np.random.default_rng(99)
    arr = rng.integers(0, 255, size=(100, 80, 3), dtype=np.uint8)
    pil_img = Image.fromarray(arr)

    t = get_transforms("val", 224)
    out1 = t(pil_img)
    out2 = t(pil_img)
    assert torch.allclose(out1, out2), "Val transforms are not deterministic!"

    t_test = get_transforms("test", 224)
    out3 = t_test(pil_img)
    out4 = t_test(pil_img)
    assert torch.allclose(out3, out4), "Test transforms are not deterministic!"
