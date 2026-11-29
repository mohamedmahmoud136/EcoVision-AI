"""Read-only visualization helpers for COCO detection audits."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageDraw


def save_audit_visualizations(category_distribution: pd.DataFrame, image_inventory: pd.DataFrame,
                              validation: pd.DataFrame, dataset_data_dir: Path,
                              output_dir: Path, samples: int = 9) -> None:
    """Save aggregate charts and valid, annotated representative image samples."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 7), dpi=140)
    ordered = category_distribution.sort_values("annotation_count", ascending=False)
    ax.bar(range(len(ordered)), ordered["annotation_count"], color="#26734d")
    ax.set(title="TACO Category Distribution", xlabel="Category (ordered by count)", ylabel="Annotations")
    ax.set_xticks(range(len(ordered))); ax.set_xticklabels(ordered["category_name"], rotation=85, ha="right", fontsize=7)
    fig.tight_layout(); fig.savefig(output_dir / "category_distribution.png", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    ax.hist(image_inventory["annotation_count"].fillna(0), bins=range(0, int(image_inventory["annotation_count"].max()) + 2), color="#3679b5", edgecolor="white")
    ax.set(title="Objects per Image", xlabel="Objects", ylabel="Images")
    fig.tight_layout(); fig.savefig(output_dir / "objects_per_image.png", bbox_inches="tight"); plt.close(fig)

    valid = validation[validation["is_valid"]].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=140)
    axes[0].hist(valid["bbox_width"], bins=40, alpha=.75, label="Width", color="#3b8c5a")
    axes[0].hist(valid["bbox_height"], bins=40, alpha=.55, label="Height", color="#e18b36")
    axes[0].set(title="Bounding-box Width and Height", xlabel="Pixels", ylabel="Annotations"); axes[0].legend()
    axes[1].scatter(valid["bbox_width"], valid["bbox_height"], s=4, alpha=.25, color="#3274a1")
    axes[1].set(title="Bounding-box Dimensions", xlabel="Width (px)", ylabel="Height (px)")
    fig.tight_layout(); fig.savefig(output_dir / "bbox_width_height_distribution.png", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    area = valid["bbox_area"].clip(lower=1)
    ax.hist(area, bins=50, color="#8a5ca8", edgecolor="white")
    ax.set_xscale("log"); ax.set(title="Bounding-box Area Distribution", xlabel="Area (pixels², log scale)", ylabel="Annotations")
    fig.tight_layout(); fig.savefig(output_dir / "bbox_area_distribution.png", bbox_inches="tight"); plt.close(fig)

    _save_representative_images(image_inventory, valid, dataset_data_dir, output_dir / "representative_annotated_images.png", samples)


def _save_representative_images(inventory: pd.DataFrame, valid: pd.DataFrame, data_dir: Path, output_path: Path, samples: int) -> None:
    rows = inventory[(~inventory["is_missing"]) & (inventory["annotation_count"] > 0)].sort_values("image_id").head(samples)
    fig, axes = plt.subplots(3, 3, figsize=(15, 15), dpi=120)
    palette = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12", "#9b59b6", "#1abc9c"]
    for ax, item in zip(axes.flat, rows.itertuples(index=False)):
        path = data_dir / item.file_name
        with Image.open(path) as source:
            image = source.convert("RGB")
        drawing = ImageDraw.Draw(image)
        annotations = valid[valid["image_id"] == item.image_id]
        for index, annotation in enumerate(annotations.itertuples(index=False)):
            x, y, width, height = annotation.bbox_x, annotation.bbox_y, annotation.bbox_width, annotation.bbox_height
            color = palette[index % len(palette)]
            drawing.rectangle((x, y, x + width, y + height), outline=color, width=max(2, min(image.width, image.height) // 300))
            drawing.text((x + 2, max(0, y - 14)), str(annotation.category_name), fill=color)
        ax.imshow(image); ax.set_title(f"ID {item.image_id}: {int(item.annotation_count)} objects", fontsize=9); ax.axis("off")
    for ax in axes.flat[len(rows):]: ax.axis("off")
    fig.suptitle("Representative TACO Images with Valid COCO Bounding Boxes", fontsize=14, fontweight="bold")
    fig.tight_layout(); fig.savefig(output_path, bbox_inches="tight"); plt.close(fig)
