"""PyTorch Dataset and DataLoader factories for classification training.

Provides:
- WasteClassificationDataset: reads from split CSV manifest, loads images
  with PIL (always RGB), applies architecture-specific transforms.
- get_transforms(): returns train/val/test transforms for ResNet50 / EfficientNetB0.
- create_dataloaders(): one-call factory returning train, val, test DataLoaders
  plus metadata (class_names, label_map, class_weights tensor).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from src.utils.config import (
    CLASSIFICATION_RAW_DIR,
    RANDOM_SEED,
    SPLITS_DIR,
)

# ImageNet normalization — used for both ResNet50 and EfficientNetB0
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Default input size for both architectures (224x224)
DEFAULT_INPUT_SIZE = 224


@dataclass(frozen=True)
class _SeedWorker:
    """Picklable worker initializer required by Windows multiprocessing."""

    base_seed: int

    def __call__(self, worker_id: int) -> None:
        worker_seed = self.base_seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)


@dataclass
class DataConfig:
    """Runtime configuration for dataset and dataloader creation."""

    dataset_dir: Path = CLASSIFICATION_RAW_DIR
    splits_dir: Path = SPLITS_DIR
    input_size: int = DEFAULT_INPUT_SIZE
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    random_seed: int = RANDOM_SEED


class WasteClassificationDataset(Dataset):
    """PyTorch Dataset that loads images from split CSV manifests.

    Always loads images as RGB via PIL with EXIF transpose.
    Accepts any torchvision/albumentations-compatible transform.
    """

    def __init__(
        self,
        manifest_csv: Path,
        dataset_dir: Path,
        transform: Any = None,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.transform = transform
        df = pd.read_csv(manifest_csv)
        self.relative_paths = df["relative_path"].tolist()
        self.labels = df["label"].tolist()
        self.class_names = sorted(df["class_name"].unique())

    def __len__(self) -> int:
        return len(self.relative_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path = self.dataset_dir / self.relative_paths[idx]
        with Image.open(img_path) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, self.labels[idx]


def get_transforms(
    split: str,
    input_size: int = DEFAULT_INPUT_SIZE,
) -> T.Compose:
    """Return torchvision transforms for a given split.

    Args:
        split: One of 'train', 'val', 'test'.
        input_size: Target spatial resolution (default 224).

    Returns:
        A torchvision.transforms.Compose pipeline.
    """
    if split == "train":
        return T.Compose([
            T.RandomResizedCrop(input_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            T.RandomRotation(degrees=10),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        # Val and test: deterministic resize + center crop
        resize_dim = int(input_size * 256 / 224)  # ~256 for 224
        return T.Compose([
            T.Resize(resize_dim),
            T.CenterCrop(input_size),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def create_dataloaders(
    config: DataConfig | None = None,
) -> dict[str, Any]:
    """Create train/val/test DataLoaders and return metadata.

    Returns:
        Dictionary with keys:
        - 'train_loader', 'val_loader', 'test_loader': DataLoader instances
        - 'class_names': sorted list of class name strings
        - 'label_map': dict mapping class_name -> int label
        - 'class_weights': torch.FloatTensor of shape (num_classes,) for loss weighting
        - 'num_classes': int
        - 'split_sizes': dict with 'train', 'val', 'test' counts
    """
    cfg = config or DataConfig()

    train_csv = cfg.splits_dir / "train.csv"
    val_csv = cfg.splits_dir / "val.csv"
    test_csv = cfg.splits_dir / "test.csv"
    summary_json = cfg.splits_dir / "split_summary.json"

    for f in [train_csv, val_csv, test_csv, summary_json]:
        if not f.exists():
            raise FileNotFoundError(f"Required split file missing: {f}. Run Phase 3 preprocessing first.")

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    label_map = summary["label_encoding"]
    class_weights_dict = summary["class_weights"]
    class_names = sorted(label_map.keys())
    num_classes = len(class_names)

    # Build class weights tensor in label order
    weight_tensor = torch.zeros(num_classes, dtype=torch.float32)
    for cls_name, label_idx in label_map.items():
        weight_tensor[label_idx] = class_weights_dict[cls_name]

    # Create datasets
    train_ds = WasteClassificationDataset(
        train_csv, cfg.dataset_dir, transform=get_transforms("train", cfg.input_size)
    )
    val_ds = WasteClassificationDataset(
        val_csv, cfg.dataset_dir, transform=get_transforms("val", cfg.input_size)
    )
    test_ds = WasteClassificationDataset(
        test_csv, cfg.dataset_dir, transform=get_transforms("test", cfg.input_size)
    )

    g = torch.Generator()
    g.manual_seed(cfg.random_seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
        worker_init_fn=_SeedWorker(cfg.random_seed),
        generator=g,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
        persistent_workers=cfg.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
        persistent_workers=cfg.num_workers > 0,
    )

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "class_names": class_names,
        "label_map": label_map,
        "class_weights": weight_tensor,
        "num_classes": num_classes,
        "split_sizes": {
            "train": len(train_ds),
            "val": len(val_ds),
            "test": len(test_ds),
        },
    }
