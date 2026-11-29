"""Comprehensive Phase 1 audit for the Garbage Classification dataset.

This module inspects the dataset directory in strictly read-only mode,
validates every file, detects corruption and duplicates (byte-level,
pixel-level, and perceptual dHash), analyzes class imbalance and image
dimensions, and saves structured reports and visualizations.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps, UnidentifiedImageError

from src.utils.config import (
    AUDIT_RESULTS_DIR,
    CLASSIFICATION_RAW_DIR,
    CLASSIFICATION_VIZ_DIR,
    IMAGE_EXTENSIONS,
    RANDOM_SEED,
    ensure_dir,
)

# Precomputed bit-count lookup table for fast vectorized Hamming distance on uint8 bytes.
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass(frozen=True)
class AuditConfig:
    """Configuration for running the classification dataset audit."""

    dataset_dir: Path = CLASSIFICATION_RAW_DIR
    output_dir: Path = AUDIT_RESULTS_DIR
    viz_dir: Path = CLASSIFICATION_VIZ_DIR
    near_dup_max_distance: int = 4
    random_seed: int = RANDOM_SEED
    samples_per_class: int = 4


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compute_dhash_hex(rgb_image: Image.Image) -> str:
    """Compute a 64-bit horizontal difference hash (dHash) as a 16-char hex string."""
    gray = rgb_image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    packed = np.packbits(bits.astype(np.uint8))
    return packed.tobytes().hex()


def inspect_structure(dataset_dir: Path) -> dict[str, Any]:
    """Inspect top-level and nested directory structure without modifying files."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    top_entries = sorted(dataset_dir.iterdir(), key=lambda p: p.name.lower())
    class_dirs = [p for p in top_entries if p.is_dir()]
    top_level_files = [p.name for p in top_entries if p.is_file()]

    nested_dirs: list[str] = []
    unusual_files: list[dict[str, Any]] = []
    file_records: list[tuple[str, Path]] = []

    for class_dir in class_dirs:
        for item in sorted(class_dir.rglob("*")):
            if item.is_dir():
                nested_dirs.append(str(item.relative_to(dataset_dir)))
                continue
            rel = str(item.relative_to(dataset_dir))
            ext = item.suffix.lower()
            if ext not in IMAGE_EXTENSIONS or item.name.startswith("."):
                unusual_files.append(
                    {
                        "class_name": class_dir.name,
                        "relative_path": rel,
                        "extension": ext,
                        "file_size_bytes": item.stat().st_size,
                        "reason": "unsupported_extension_or_hidden",
                    }
                )
            file_records.append((class_dir.name, item))

    return {
        "class_names": [d.name for d in class_dirs],
        "top_level_files": top_level_files,
        "nested_dirs": nested_dirs,
        "unusual_files": unusual_files,
        "file_records": file_records,
    }


def _inspect_single_image(
    class_name: str, file_path: Path, dataset_dir: Path
) -> dict[str, Any]:
    """Validate one image file and extract integrity, dimension, and hash metadata."""
    rel_path = str(file_path.relative_to(dataset_dir))
    stat = file_path.stat()
    record: dict[str, Any] = {
        "class_name": class_name,
        "filename": file_path.name,
        "relative_path": rel_path,
        "extension": file_path.suffix.lower(),
        "file_size_bytes": stat.st_size,
        "format": None,
        "mode": None,
        "width": None,
        "height": None,
        "aspect_ratio": None,
        "pixel_count": None,
        "exif_orientation": 1,
        "is_corrupt": False,
        "error": "",
        "sha256_file": "",
        "sha256_pixels": "",
        "dhash": "",
    }

    if stat.st_size == 0:
        record["is_corrupt"] = True
        record["error"] = "Zero-byte file"
        return record

    try:
        raw_bytes = file_path.read_bytes()
        record["sha256_file"] = _sha256_bytes(raw_bytes)
    except OSError as exc:
        record["is_corrupt"] = True
        record["error"] = f"Read error: {exc}"
        return record

    try:
        with Image.open(file_path) as img_verify:
            img_format = img_verify.format
            img_verify.verify()

        with Image.open(file_path) as img:
            exif = img.getexif()
            orientation = int(exif.get(274, 1)) if exif else 1
            img.load()
            record["format"] = img_format or img.format
            record["mode"] = img.mode
            record["width"] = int(img.width)
            record["height"] = int(img.height)
            record["aspect_ratio"] = round(img.width / img.height, 4) if img.height else None
            record["pixel_count"] = int(img.width * img.height)
            record["exif_orientation"] = orientation

            # Normalize orientation & RGB representation for pixel hash and dHash.
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            rgb_bytes = np.asarray(rgb_img, dtype=np.uint8).tobytes()
            record["sha256_pixels"] = _sha256_bytes(rgb_bytes)
            record["dhash"] = _compute_dhash_hex(rgb_img)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        record["is_corrupt"] = True
        record["error"] = f"{type(exc).__name__}: {exc}"

    return record


def find_exact_duplicates(df: pd.DataFrame, hash_col: str) -> pd.DataFrame:
    """Return all rows belonging to duplicate groups for the given hash column."""
    valid = df[(~df["is_corrupt"]) & (df[hash_col] != "")].copy()
    counts = valid[hash_col].value_counts()
    dup_hashes = counts[counts > 1].index
    if len(dup_hashes) == 0:
        return pd.DataFrame(
            columns=[
                "group_id",
                hash_col,
                "group_size",
                "is_cross_class",
                "classes_involved",
                "class_name",
                "relative_path",
                "width",
                "height",
                "file_size_bytes",
            ]
        )

    dups = valid[valid[hash_col].isin(dup_hashes)].copy()
    group_map = {h: idx + 1 for idx, h in enumerate(dup_hashes)}
    dups["group_id"] = dups[hash_col].map(group_map)

    group_stats = (
        dups.groupby("group_id")["class_name"]
        .agg(
            group_size="count",
            n_classes="nunique",
            classes_involved=lambda s: "|".join(sorted(s.unique())),
        )
        .reset_index()
    )
    group_stats["is_cross_class"] = group_stats["n_classes"] > 1

    merged = dups.merge(group_stats.drop(columns=["n_classes"]), on="group_id", how="left")
    cols = [
        "group_id",
        hash_col,
        "group_size",
        "is_cross_class",
        "classes_involved",
        "class_name",
        "relative_path",
        "width",
        "height",
        "file_size_bytes",
    ]
    return merged[cols].sort_values(["group_id", "class_name", "relative_path"]).reset_index(drop=True)


def find_near_duplicates(
    df: pd.DataFrame, max_distance: int = 4, batch_size: int = 256
) -> pd.DataFrame:
    """Find image pairs with dHash Hamming distance <= max_distance (excluding exact file matches)."""
    columns = [
        "path_a",
        "class_a",
        "path_b",
        "class_b",
        "dhash_distance",
        "is_cross_class",
        "exact_pixel_match",
        "width_a",
        "height_a",
        "width_b",
        "height_b",
    ]
    valid = df[(~df["is_corrupt"]) & (df["dhash"] != "")].reset_index(drop=True)
    n = len(valid)
    if n < 2:
        return pd.DataFrame(columns=columns)

    hash_bytes = np.array(
        [np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in valid["dhash"]],
        dtype=np.uint8,
    )
    paths = valid["relative_path"].to_numpy()
    classes = valid["class_name"].to_numpy()
    file_hashes = valid["sha256_file"].to_numpy()
    pixel_hashes = valid["sha256_pixels"].to_numpy()
    widths = valid["width"].to_numpy()
    heights = valid["height"].to_numpy()

    rows: list[dict[str, Any]] = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xor_arr = hash_bytes[start:end, None, :] ^ hash_bytes[None, :, :]
        dists = _POPCOUNT_LUT[xor_arr].sum(axis=2, dtype=np.uint8)

        # Keep upper triangle only (j > i) and distance <= max_distance.
        local_i, j = np.where(dists <= max_distance)
        global_i = local_i + start
        mask = j > global_i
        global_i = global_i[mask]
        j = j[mask]
        pair_dists = dists[local_i[mask], j]

        for idx_a, idx_b, dist in zip(global_i, j, pair_dists):
            if file_hashes[idx_a] == file_hashes[idx_b]:
                continue
            rows.append(
                {
                    "path_a": str(paths[idx_a]),
                    "class_a": str(classes[idx_a]),
                    "path_b": str(paths[idx_b]),
                    "class_b": str(classes[idx_b]),
                    "dhash_distance": int(dist),
                    "is_cross_class": bool(classes[idx_a] != classes[idx_b]),
                    "exact_pixel_match": bool(pixel_hashes[idx_a] == pixel_hashes[idx_b]),
                    "width_a": int(widths[idx_a]),
                    "height_a": int(heights[idx_a]),
                    "width_b": int(widths[idx_b]),
                    "height_b": int(heights[idx_b]),
                }
            )

    if not rows:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(rows)
        .sort_values(["dhash_distance", "is_cross_class", "class_a", "path_a"], ascending=[True, False, True, True])
        .reset_index(drop=True)
    )


def compute_class_imbalance(df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-class counts and imbalance statistics."""
    counts = df["class_name"].value_counts().sort_index()
    total = int(counts.sum())
    n_classes = int(len(counts))
    min_count = int(counts.min()) if n_classes else 0
    max_count = int(counts.max()) if n_classes else 0
    ratio = round(max_count / min_count, 2) if min_count > 0 else float("inf")

    probs = counts / total if total > 0 else counts
    entropy = float(-sum(p * math.log2(p) for p in probs if p > 0))
    max_entropy = math.log2(n_classes) if n_classes > 1 else 1.0
    normalized_entropy = round(entropy / max_entropy, 4) if max_entropy > 0 else 1.0

    per_class = [
        {
            "class_name": cls,
            "count": int(cnt),
            "percentage": round((cnt / total) * 100, 2) if total else 0.0,
        }
        for cls, cnt in counts.items()
    ]

    return {
        "total_images": total,
        "num_classes": n_classes,
        "min_class": {"name": str(counts.idxmin()), "count": min_count} if n_classes else None,
        "max_class": {"name": str(counts.idxmax()), "count": max_count} if n_classes else None,
        "mean_per_class": round(float(counts.mean()), 2) if n_classes else 0.0,
        "median_per_class": round(float(counts.median()), 2) if n_classes else 0.0,
        "std_per_class": round(float(counts.std(ddof=1)), 2) if n_classes > 1 else 0.0,
        "imbalance_ratio_max_min": ratio,
        "normalized_shannon_entropy": normalized_entropy,
        "per_class": per_class,
    }


def _plot_class_distribution(imbalance: dict[str, Any], out_path: Path) -> None:
    """Create and save the class distribution bar chart."""
    per_cls = pd.DataFrame(imbalance["per_class"]).sort_values("count", ascending=False)
    mean_val = imbalance["mean_per_class"]
    median_val = imbalance["median_per_class"]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=150)
    palette = sns.color_palette("viridis", n_colors=len(per_cls))
    bars = ax.bar(per_cls["class_name"], per_cls["count"], color=palette, edgecolor="#222222", linewidth=0.6)

    ax.axhline(mean_val, color="#d62728", linestyle="--", linewidth=1.4, label=f"Mean ({mean_val:.0f})")
    ax.axhline(median_val, color="#1f77b4", linestyle=":", linewidth=1.6, label=f"Median ({median_val:.0f})")

    for bar, (_, row) in zip(bars, per_cls.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(per_cls["count"]) * 0.015,
            f"{row['count']:,}\n({row['percentage']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_title(
        f"Garbage Classification Dataset — Class Distribution (N = {imbalance['total_images']:,}, "
        f"Imbalance Ratio = {imbalance['imbalance_ratio_max_min']:.2f}x)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Class", fontsize=11)
    ax.set_ylabel("Image Count", fontsize=11)
    ax.set_ylim(0, max(per_cls["count"]) * 1.16)
    plt.xticks(rotation=30, ha="right")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_dimensions_analysis(df: pd.DataFrame, out_path: Path) -> None:
    """Create and save a 4-panel image dimensions, aspect ratio, format, and file-size chart."""
    valid = df[~df["is_corrupt"]].copy()
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)

    # Panel 1: Width vs Height scatter (sampled if huge, or alpha-blended)
    ax1 = axes[0, 0]
    ax1.scatter(valid["width"], valid["height"], alpha=0.22, s=12, color="#2b5c8f", edgecolors="none")
    max_dim = max(valid["width"].max(), valid["height"].max())
    ax1.plot([0, max_dim], [0, max_dim], linestyle="--", color="#d62728", linewidth=1, label="1:1 Square")
    ax1.set_title("Image Width vs Height", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Width (px)")
    ax1.set_ylabel("Height (px)")
    ax1.legend()

    # Panel 2: Aspect ratio distribution
    ax2 = axes[0, 1]
    clipped_ar = valid["aspect_ratio"].clip(upper=3.0)
    sns.histplot(clipped_ar, bins=40, kde=True, ax=ax2, color="#2a9d8f")
    ax2.axvline(1.0, color="#d62728", linestyle="--", linewidth=1.2, label="1.0 (Square)")
    ax2.set_title("Aspect Ratio Distribution (Width / Height, clipped at 3.0)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Aspect Ratio")
    ax2.set_ylabel("Count")
    ax2.legend()

    # Panel 3: Top resolution pairs
    ax3 = axes[1, 0]
    res_series = (valid["width"].astype(str) + "x" + valid["height"].astype(str)).value_counts().head(12)
    sns.barplot(x=res_series.values, y=res_series.index, ax=ax3, color="#e76f51")
    ax3.set_title("Top 12 Image Resolutions", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Image Count")
    ax3.set_ylabel("Resolution (WxH)")

    # Panel 4: File size distribution (KB)
    ax4 = axes[1, 1]
    sizes_kb = valid["file_size_bytes"] / 1024.0
    sns.histplot(sizes_kb.clip(upper=sizes_kb.quantile(0.99)), bins=40, kde=True, ax=ax4, color="#6d597a")
    ax4.set_title("File Size Distribution (KB, <= 99th percentile)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("File Size (KB)")
    ax4.set_ylabel("Count")

    fig.suptitle("Garbage Classification Dataset — Image Dimensions & File Properties", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_representative_samples(
    df: pd.DataFrame, dataset_dir: Path, out_path: Path, samples_per_class: int, seed: int
) -> None:
    """Create and save a grid of representative sample images from every class."""
    valid = df[~df["is_corrupt"]].copy()
    classes = sorted(valid["class_name"].unique())
    n_classes = len(classes)
    rng = np.random.default_rng(seed)

    fig, axes = plt.subplots(
        n_classes, samples_per_class, figsize=(samples_per_class * 3.0, n_classes * 2.5), dpi=130, squeeze=False
    )

    for row_idx, cls in enumerate(classes):
        cls_df = valid[valid["class_name"] == cls]
        chosen_indices = rng.choice(cls_df.index.to_numpy(), size=min(samples_per_class, len(cls_df)), replace=False)
        for col_idx in range(samples_per_class):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx >= len(chosen_indices):
                continue
            row = cls_df.loc[chosen_indices[col_idx]]
            img_path = dataset_dir / row["relative_path"]
            with Image.open(img_path) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                ax.imshow(rgb)
            title = f"{cls} ({row['width']}x{row['height']})" if col_idx == 0 else f"{row['width']}x{row['height']}"
            ax.set_title(title, fontsize=9, fontweight="bold" if col_idx == 0 else "normal")

    fig.suptitle("Representative Sample Images per Class (Random Seed = 42)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_duplicate_examples(
    exact_df: pd.DataFrame,
    near_df: pd.DataFrame,
    dataset_dir: Path,
    out_path: Path,
    max_pairs: int = 6,
) -> bool:
    """Visualize sample exact and near-duplicate pairs (prioritizing cross-class pairs)."""
    pairs: list[tuple[str, str, str, str, str]] = []

    if not exact_df.empty:
        # Prioritize cross-class exact duplicate groups first
        grouped = exact_df.sort_values("is_cross_class", ascending=False).groupby("group_id", sort=False)
        for _, grp in grouped:
            if len(grp) >= 2:
                r1, r2 = grp.iloc[0], grp.iloc[1]
                tag = "EXACT-BYTE (Cross-Class)" if r1["is_cross_class"] else "EXACT-BYTE (Same-Class)"
                pairs.append((tag, r1["class_name"], r1["relative_path"], r2["class_name"], r2["relative_path"]))
            if len(pairs) >= max_pairs // 2:
                break

    if not near_df.empty:
        prioritized = near_df.sort_values(["is_cross_class", "dhash_distance"], ascending=[False, True])
        for _, row in prioritized.iterrows():
            tag = (
                f"NEAR dHash={row['dhash_distance']} "
                f"({'Cross-Class' if row['is_cross_class'] else 'Same-Class'})"
            )
            pairs.append((tag, row["class_a"], row["path_a"], row["class_b"], row["path_b"]))
            if len(pairs) >= max_pairs:
                break

    if not pairs:
        return False

    fig, axes = plt.subplots(len(pairs), 2, figsize=(8, len(pairs) * 3.0), dpi=130)
    if len(pairs) == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, (tag, cls_a, path_a, cls_b, path_b) in enumerate(pairs):
        for col, (cls, rel_p) in enumerate([(cls_a, path_a), (cls_b, path_b)]):
            ax = axes[i, col]
            ax.axis("off")
            with Image.open(dataset_dir / rel_p) as img:
                ax.imshow(ImageOps.exif_transpose(img).convert("RGB"))
            prefix = f"[{tag}]\n" if col == 0 else "\n"
            ax.set_title(f"{prefix}{cls}: {Path(rel_p).name}", fontsize=8.5)

    fig.suptitle("Sample Detected Exact & Potential Duplicate Pairs", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def _build_audit_markdown(summary: dict[str, Any], generated_files: list[str]) -> str:
    """Format a comprehensive markdown dataset audit & integrity report."""
    imb = summary["imbalance"]
    dims = summary["dimensions"]
    integrity = summary["integrity"]
    dups = summary["duplicates"]

    lines = [
        "# Classification Dataset Audit & Integrity Report",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Dataset Path**: `{summary['dataset_dir']}`",
        f"- **Total Files Scanned**: `{summary['total_files_scanned']:,}`",
        f"- **Valid Images**: `{integrity['valid_images']:,}`",
        f"- **Corrupted / Unreadable Images**: `{integrity['corrupt_images']:,}`",
        f"- **Actual Classes**: `{imb['num_classes']}`",
        "",
        "## 1. Folder Structure & Class Inventory",
        "",
        f"- **Top-level unexpected files**: `{summary['structure']['top_level_files']}`",
        f"- **Nested subdirectories inside classes**: `{summary['structure']['nested_dirs']}`",
        f"- **Unusual / non-image files**: `{len(summary['structure']['unusual_files'])}`",
        "",
        "| # | Class Name | Image Count | Share (%) |",
        "|---:|---|---:|---:|",
    ]
    for idx, row in enumerate(imb["per_class"], start=1):
        lines.append(f"| {idx} | `{row['class_name']}` | {row['count']:,} | {row['percentage']:.2f}% |")

    lines.extend(
        [
            "",
            "## 2. Class Imbalance Analysis",
            "",
            f"- **Largest Class**: `{imb['max_class']['name']}` ({imb['max_class']['count']:,} images)",
            f"- **Smallest Class**: `{imb['min_class']['name']}` ({imb['min_class']['count']:,} images)",
            f"- **Imbalance Ratio (Max / Min)**: `{imb['imbalance_ratio_max_min']:.2f}x`",
            f"- **Mean / Median per Class**: `{imb['mean_per_class']:.2f}` / `{imb['median_per_class']:.2f}` (Std: `{imb['std_per_class']:.2f}`)",
            f"- **Normalized Shannon Entropy**: `{imb['normalized_shannon_entropy']:.4f}` (1.0 = perfectly balanced)",
            "",
            "## 3. Image Formats, Color Modes & Dimensions",
            "",
            f"- **File Extensions**: `{summary['formats']['extensions']}`",
            f"- **Actual Decoded Formats**: `{summary['formats']['decoded_formats']}`",
            f"- **Color Modes**: `{summary['formats']['color_modes']}`",
            f"- **Non-default EXIF Orientations (!= 1)**: `{integrity['non_default_exif_orientation_count']:,}`",
            f"- **Width (px)**: min={dims['width']['min']}, median={dims['width']['median']}, mean={dims['width']['mean']}, max={dims['width']['max']}",
            f"- **Height (px)**: min={dims['height']['min']}, median={dims['height']['median']}, mean={dims['height']['mean']}, max={dims['height']['max']}",
            f"- **Aspect Ratio (W/H)**: min={dims['aspect_ratio']['min']}, median={dims['aspect_ratio']['median']}, max={dims['aspect_ratio']['max']}",
            f"- **File Size (KB)**: min={dims['file_size_kb']['min']}, median={dims['file_size_kb']['median']}, mean={dims['file_size_kb']['mean']}, max={dims['file_size_kb']['max']}",
            "",
            "## 4. Integrity & Duplicate Findings",
            "",
            f"- **Zero-byte files**: `{integrity['zero_byte_files']:,}`",
            f"- **Corrupted images**: `{integrity['corrupt_images']:,}`",
            f"- **Exact Byte-Level Duplicate Groups**: `{dups['exact_byte']['group_count']:,}` ({dups['exact_byte']['total_files_in_groups']:,} files; {dups['exact_byte']['excess_copies']:,} redundant copies; {dups['exact_byte']['cross_class_groups']:,} cross-class groups)",
            f"- **Exact Pixel-Level Duplicate Groups**: `{dups['exact_pixel']['group_count']:,}` ({dups['exact_pixel']['total_files_in_groups']:,} files; {dups['exact_pixel']['excess_copies']:,} redundant copies; {dups['exact_pixel']['cross_class_groups']:,} cross-class groups)",
            f"- **Potential Near-Duplicates (dHash <= {dups['near_dhash']['max_distance']}, excluding exact byte matches)**: `{dups['near_dhash']['pair_count']:,}` pairs ({dups['near_dhash']['cross_class_pairs']:,} cross-class pairs)",
            "",
            "## 5. Generated Artifacts",
            "",
        ]
    )
    for fpath in generated_files:
        lines.append(f"- `{fpath}`")

    return "\n".join(lines) + "\n"


def run_dataset_audit(config: AuditConfig | None = None) -> dict[str, Any]:
    """Execute the full Phase 1 read-only dataset audit and save all reports/charts."""
    cfg = config or AuditConfig()
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.viz_dir)

    structure = inspect_structure(cfg.dataset_dir)
    records = [
        _inspect_single_image(cls_name, path, cfg.dataset_dir)
        for cls_name, path in structure["file_records"]
    ]
    df = pd.DataFrame(records)

    valid_df = df[~df["is_corrupt"]]
    corrupt_df = df[df["is_corrupt"]]

    exact_byte_df = find_exact_duplicates(df, "sha256_file")
    exact_pixel_df = find_exact_duplicates(df, "sha256_pixels")
    near_dup_df = find_near_duplicates(df, max_distance=cfg.near_dup_max_distance)
    imbalance = compute_class_imbalance(df)

    def _dup_stats(dup_df: pd.DataFrame) -> dict[str, int]:
        if dup_df.empty:
            return {
                "group_count": 0,
                "total_files_in_groups": 0,
                "excess_copies": 0,
                "cross_class_groups": 0,
            }
        n_groups = int(dup_df["group_id"].nunique())
        n_files = int(len(dup_df))
        cross = int(dup_df.groupby("group_id")["is_cross_class"].first().sum())
        return {
            "group_count": n_groups,
            "total_files_in_groups": n_files,
            "excess_copies": n_files - n_groups,
            "cross_class_groups": cross,
        }

    def _stat_block(series: pd.Series) -> dict[str, float]:
        if series.empty:
            return {"min": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0}
        return {
            "min": round(float(series.min()), 2),
            "median": round(float(series.median()), 2),
            "mean": round(float(series.mean()), 2),
            "max": round(float(series.max()), 2),
        }

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_dir": str(cfg.dataset_dir),
        "total_files_scanned": int(len(df)),
        "structure": {
            "class_names": structure["class_names"],
            "top_level_files": structure["top_level_files"],
            "nested_dirs": structure["nested_dirs"],
            "unusual_files": structure["unusual_files"],
        },
        "integrity": {
            "valid_images": int(len(valid_df)),
            "corrupt_images": int(len(corrupt_df)),
            "zero_byte_files": int((df["file_size_bytes"] == 0).sum()) if not df.empty else 0,
            "non_default_exif_orientation_count": int((valid_df["exif_orientation"] != 1).sum())
            if not valid_df.empty
            else 0,
            "corrupt_file_list": corrupt_df[["relative_path", "error"]].to_dict(orient="records"),
        },
        "formats": {
            "extensions": {str(k): int(v) for k, v in df["extension"].value_counts().items()} if not df.empty else {},
            "decoded_formats": {str(k): int(v) for k, v in valid_df["format"].value_counts().items()}
            if not valid_df.empty
            else {},
            "color_modes": {str(k): int(v) for k, v in valid_df["mode"].value_counts().items()}
            if not valid_df.empty
            else {},
        },
        "dimensions": {
            "width": _stat_block(valid_df["width"].astype(float)) if not valid_df.empty else _stat_block(pd.Series(dtype=float)),
            "height": _stat_block(valid_df["height"].astype(float)) if not valid_df.empty else _stat_block(pd.Series(dtype=float)),
            "aspect_ratio": _stat_block(valid_df["aspect_ratio"].astype(float)) if not valid_df.empty else _stat_block(pd.Series(dtype=float)),
            "file_size_kb": _stat_block(valid_df["file_size_bytes"].astype(float) / 1024.0) if not valid_df.empty else _stat_block(pd.Series(dtype=float)),
            "top_10_resolutions": (
                {
                    str(k): int(v)
                    for k, v in (
                        valid_df["width"].astype(str) + "x" + valid_df["height"].astype(str)
                    )
                    .value_counts()
                    .head(10)
                    .items()
                }
                if not valid_df.empty
                else {}
            ),
        },
        "imbalance": imbalance,
        "duplicates": {
            "exact_byte": _dup_stats(exact_byte_df),
            "exact_pixel": _dup_stats(exact_pixel_df),
            "near_dhash": {
                "max_distance": cfg.near_dup_max_distance,
                "pair_count": int(len(near_dup_df)),
                "cross_class_pairs": int(near_dup_df["is_cross_class"].sum()) if not near_dup_df.empty else 0,
                "exact_pixel_match_pairs": int(near_dup_df["exact_pixel_match"].sum())
                if not near_dup_df.empty
                else 0,
                "distance_breakdown": {
                    str(k): int(v) for k, v in near_dup_df["dhash_distance"].value_counts().sort_index().items()
                }
                if not near_dup_df.empty
                else {},
            },
        },
    }

    # Save tabular & JSON artifacts
    inventory_path = cfg.output_dir / "dataset_inventory.csv"
    exact_byte_path = cfg.output_dir / "exact_duplicates.csv"
    exact_pixel_path = cfg.output_dir / "pixel_duplicates.csv"
    near_dup_path = cfg.output_dir / "potential_duplicates.csv"
    summary_path = cfg.output_dir / "dataset_summary.json"
    report_path = cfg.output_dir / "dataset_audit_report.md"

    df.to_csv(inventory_path, index=False)
    exact_byte_df.to_csv(exact_byte_path, index=False)
    exact_pixel_df.to_csv(exact_pixel_path, index=False)
    near_dup_df.to_csv(near_dup_path, index=False)

    # Save visualizations
    class_dist_viz = cfg.viz_dir / "01_class_distribution.png"
    dims_viz = cfg.viz_dir / "01_image_dimensions_analysis.png"
    samples_viz = cfg.viz_dir / "01_representative_samples.png"
    dups_viz = cfg.viz_dir / "01_duplicate_examples.png"

    _plot_class_distribution(imbalance, class_dist_viz)
    if not valid_df.empty:
        _plot_dimensions_analysis(df, dims_viz)
        _plot_representative_samples(
            df, cfg.dataset_dir, samples_viz, samples_per_class=cfg.samples_per_class, seed=cfg.random_seed
        )
    has_dup_viz = _plot_duplicate_examples(exact_byte_df, near_dup_df, cfg.dataset_dir, dups_viz)

    generated = [
        str(inventory_path),
        str(exact_byte_path),
        str(exact_pixel_path),
        str(near_dup_path),
        str(summary_path),
        str(report_path),
        str(class_dist_viz),
    ]
    if not valid_df.empty:
        generated.extend([str(dims_viz), str(samples_viz)])
    if has_dup_viz:
        generated.append(str(dups_viz))

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_path.write_text(_build_audit_markdown(summary, generated), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_dataset_audit()
    print(
        f"Audit complete: {result['total_files_scanned']} files scanned, "
        f"{result['integrity']['valid_images']} valid, "
        f"{result['integrity']['corrupt_images']} corrupt, "
        f"{result['duplicates']['exact_byte']['group_count']} exact-byte dup groups, "
        f"{result['duplicates']['near_dhash']['pair_count']} near-dup pairs."
    )
