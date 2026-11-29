"""Phase 2: Exploratory Data Analysis (EDA) for the Garbage Classification dataset.

Analyzes per-class resolution/source bias, RGB/brightness/contrast/saturation/
white-background distributions, image sharpness and low-quality outliers,
refined color-aware duplicate verification, and connected-component leakage
clusters to inform Phase 3 preprocessing and splitting.
"""

from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageOps

from src.utils.config import (
    AUDIT_RESULTS_DIR,
    CLASSIFICATION_RAW_DIR,
    CLASSIFICATION_VIZ_DIR,
    EDA_RESULTS_DIR,
    RANDOM_SEED,
    ensure_dir,
)


@dataclass(frozen=True)
class EDAConfig:
    """Configuration for Phase 2 EDA."""

    dataset_dir: Path = CLASSIFICATION_RAW_DIR
    audit_dir: Path = AUDIT_RESULTS_DIR
    output_dir: Path = EDA_RESULTS_DIR
    viz_dir: Path = CLASSIFICATION_VIZ_DIR
    max_workers: int = 8
    rgb_near_dup_cosine_min: float = 0.992
    rgb_near_dup_mae_max: float = 0.045
    random_seed: int = RANDOM_SEED


def _compute_image_quality_and_color(row: dict[str, Any], dataset_dir: Path) -> dict[str, Any]:
    """Extract RGB statistics, HSV saturation, white-background ratio, sharpness, and 16x16 signature."""
    rel_path = row["relative_path"]
    img_path = dataset_dir / rel_path
    with Image.open(img_path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        thumb = np.asarray(rgb.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    r_mean, g_mean, b_mean = arr.mean(axis=(0, 1)).tolist()
    r_std, g_std, b_std = arr.std(axis=(0, 1)).tolist()

    # Standard Rec.601 luminance
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    brightness = float(lum.mean())
    contrast = float(lum.std())

    # HSV saturation via OpenCV on uint8 BGR or RGB
    u8_rgb = (arr * 255.0).astype(np.uint8)
    hsv = cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2HSV)
    saturation_mean = float(hsv[:, :, 1].mean() / 255.0)

    # White/near-white studio background proxy
    white_bg_ratio = float(np.all(arr >= (240.0 / 255.0), axis=2).mean())

    # Sharpness via Laplacian variance on standardized 224x224 grayscale
    gray_224 = cv2.resize(cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2GRAY), (224, 224))
    laplacian_var = float(cv2.Laplacian(gray_224, cv2.CV_64F).var())

    return {
        "relative_path": rel_path,
        "class_name": row["class_name"],
        "r_mean": round(r_mean, 5),
        "g_mean": round(g_mean, 5),
        "b_mean": round(b_mean, 5),
        "r_std": round(r_std, 5),
        "g_std": round(g_std, 5),
        "b_std": round(b_std, 5),
        "brightness": round(brightness, 5),
        "contrast": round(contrast, 5),
        "saturation_mean": round(saturation_mean, 5),
        "white_bg_ratio": round(white_bg_ratio, 5),
        "laplacian_var": round(laplacian_var, 2),
        "_thumb_vec": thumb.reshape(-1),
    }


def extract_all_image_metrics(
    inventory_df: pd.DataFrame, dataset_dir: Path, max_workers: int = 8
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute quality and color metrics across all valid images in parallel."""
    valid_rows = inventory_df[~inventory_df["is_corrupt"]].to_dict(orient="records")
    records: list[dict[str, Any]] = []
    thumb_map: dict[str, np.ndarray] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(lambda r: _compute_image_quality_and_color(r, dataset_dir), valid_rows))

    for res in results:
        thumb_map[res["relative_path"]] = res.pop("_thumb_vec")
        records.append(res)

    metrics_df = pd.DataFrame(records)
    merged = inventory_df[~inventory_df["is_corrupt"]].merge(
        metrics_df.drop(columns=["class_name"]), on="relative_path", how="left"
    )
    return merged, thumb_map


def refine_near_duplicates(
    near_df: pd.DataFrame,
    thumb_map: dict[str, np.ndarray],
    cosine_min: float = 0.992,
    mae_max: float = 0.045,
) -> pd.DataFrame:
    """Score dHash near-duplicate candidates using 16x16 RGB cosine similarity and MAE."""
    if near_df.empty:
        out = near_df.copy()
        for col in ["rgb_cosine_sim", "rgb_mae", "is_verified_near_dup"]:
            out[col] = pd.Series(dtype=float if col != "is_verified_near_dup" else bool)
        return out

    cosines: list[float] = []
    maes: list[float] = []
    verified: list[bool] = []

    for row in near_df.itertuples(index=False):
        va = thumb_map.get(row.path_a)
        vb = thumb_map.get(row.path_b)
        if va is None or vb is None:
            cosines.append(0.0)
            maes.append(1.0)
            verified.append(False)
            continue
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        cos_sim = float(np.dot(va, vb) / denom) if denom > 0 else 0.0
        mae = float(np.mean(np.abs(va - vb)))
        is_dup = (cos_sim >= cosine_min) and (mae <= mae_max)
        cosines.append(round(cos_sim, 6))
        maes.append(round(mae, 6))
        verified.append(is_dup)

    scored = near_df.copy()
    scored["rgb_cosine_sim"] = cosines
    scored["rgb_mae"] = maes
    scored["is_verified_near_dup"] = verified
    return scored.sort_values(
        ["is_verified_near_dup", "rgb_mae", "dhash_distance"],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def build_leakage_clusters(
    inventory_df: pd.DataFrame,
    exact_df: pd.DataFrame,
    verified_near_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build connected-component leakage clusters combining exact and verified near-duplicates."""
    valid = inventory_df[~inventory_df["is_corrupt"]].copy().reset_index(drop=True)
    paths = valid["relative_path"].tolist()
    parent = {p: p for p in paths}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    if not exact_df.empty:
        for _, grp in exact_df.groupby("group_id"):
            members = grp["relative_path"].tolist()
            for m in members[1:]:
                if members[0] in parent and m in parent:
                    union(members[0], m)

    if not verified_near_df.empty:
        true_near = verified_near_df[verified_near_df["is_verified_near_dup"]]
        for row in true_near.itertuples(index=False):
            if row.path_a in parent and row.path_b in parent:
                union(row.path_a, row.path_b)

    comp_map: dict[str, list[str]] = defaultdict(list)
    for p in paths:
        comp_map[find(p)].append(p)

    # Assign deterministic cluster IDs sorted by cluster size desc, then first path
    sorted_comps = sorted(comp_map.values(), key=lambda m: (-len(m), sorted(m)[0]))
    path_to_cluster: dict[str, int] = {}
    cluster_sizes: dict[int, int] = {}
    for cid, members in enumerate(sorted_comps, start=1):
        cluster_sizes[cid] = len(members)
        for m in members:
            path_to_cluster[m] = cid

    clusters_df = valid[["relative_path", "class_name", "width", "height", "sha256_file"]].copy()
    clusters_df["cluster_id"] = clusters_df["relative_path"].map(path_to_cluster)
    clusters_df["cluster_size"] = clusters_df["cluster_id"].map(cluster_sizes)
    cross_map = (
        clusters_df.groupby("cluster_id")["class_name"].nunique().gt(1).to_dict()
    )
    clusters_df["is_cross_class_cluster"] = clusters_df["cluster_id"].map(cross_map)
    return clusters_df.sort_values(
        ["cluster_size", "cluster_id", "class_name", "relative_path"],
        ascending=[False, True, True, True],
    ).reset_index(drop=True)


def _plot_dimensions_and_bias(df: pd.DataFrame, out_path: Path) -> None:
    """Plot per-class resolution/aspect-ratio/file-size distributions and source resolution signatures."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=150)
    order = df["class_name"].value_counts().index.tolist()

    # Panel 1: Aspect Ratio per Class
    ax1 = axes[0, 0]
    plot_df = df.copy()
    plot_df["aspect_ratio_clipped"] = plot_df["aspect_ratio"].clip(upper=2.5)
    sns.boxplot(data=plot_df, x="class_name", y="aspect_ratio_clipped", order=order, ax=ax1, color="#457b9d")
    ax1.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.2)
    ax1.set_title("Aspect Ratio (W/H) by Class (clipped at 2.5)", fontweight="bold")
    ax1.set_xlabel("")
    ax1.set_ylabel("Aspect Ratio")
    ax1.tick_params(axis="x", rotation=35)

    # Panel 2: File Size (KB) per Class
    ax2 = axes[0, 1]
    plot_df["size_kb"] = plot_df["file_size_bytes"] / 1024.0
    sns.boxplot(data=plot_df, x="class_name", y="size_kb", order=order, ax=ax2, color="#2a9d8f")
    ax2.set_title("File Size (KB) by Class", fontweight="bold")
    ax2.set_xlabel("")
    ax2.set_ylabel("File Size (KB)")
    ax2.tick_params(axis="x", rotation=35)

    # Panel 3: Top Resolution Signatures per Class (Source Bias Check)
    ax3 = axes[1, 0]
    plot_df["res_str"] = plot_df["width"].astype(str) + "x" + plot_df["height"].astype(str)
    top_res = plot_df["res_str"].value_counts().head(5).index.tolist()
    plot_df["res_bucket"] = np.where(plot_df["res_str"].isin(top_res), plot_df["res_str"], "Other")
    ctab = pd.crosstab(plot_df["class_name"], plot_df["res_bucket"], normalize="index").loc[order] * 100.0
    ctab.plot(kind="bar", stacked=True, ax=ax3, colormap="tab10", edgecolor="white", linewidth=0.4)
    ax3.set_title("Resolution Signature Share (%) per Class (Source-Bias Indicator)", fontweight="bold")
    ax3.set_xlabel("")
    ax3.set_ylabel("Share (%)")
    ax3.tick_params(axis="x", rotation=35)
    ax3.legend(title="Resolution", bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)

    # Panel 4: Image Pixel Area (Megapixels)
    ax4 = axes[1, 1]
    plot_df["megapixels"] = (plot_df["width"] * plot_df["height"]) / 1e6
    sns.violinplot(data=plot_df, x="class_name", y="megapixels", order=order, ax=ax4, color="#e76f51", cut=0)
    ax4.set_title("Image Area (Megapixels) by Class", fontweight="bold")
    ax4.set_xlabel("")
    ax4.set_ylabel("Megapixels")
    ax4.tick_params(axis="x", rotation=35)

    fig.suptitle("Phase 2 EDA — Per-Class Dimensions, File Sizes & Source Resolution Bias", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_color_and_background(df: pd.DataFrame, out_path: Path) -> None:
    """Plot RGB profiles, white-background ratio, brightness/contrast, and sharpness per class."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=150)
    order = df.groupby("class_name")["white_bg_ratio"].median().sort_values(ascending=False).index.tolist()

    # Panel 1: White/near-white background fraction per class
    ax1 = axes[0, 0]
    sns.boxplot(data=df, x="class_name", y="white_bg_ratio", order=order, ax=ax1, color="#90be6d")
    ax1.set_title("Near-White Background Ratio (R,G,B >= 240) by Class", fontweight="bold")
    ax1.set_xlabel("")
    ax1.set_ylabel("Pixel Fraction")
    ax1.tick_params(axis="x", rotation=35)

    # Panel 2: Mean RGB per class
    ax2 = axes[0, 1]
    rgb_means = df.groupby("class_name")[["r_mean", "g_mean", "b_mean"]].mean().loc[order]
    x = np.arange(len(order))
    w = 0.26
    ax2.bar(x - w, rgb_means["r_mean"], width=w, color="#e63946", label="Red")
    ax2.bar(x, rgb_means["g_mean"], width=w, color="#2a9d8f", label="Green")
    ax2.bar(x + w, rgb_means["b_mean"], width=w, color="#457b9d", label="Blue")
    ax2.set_xticks(x)
    ax2.set_xticklabels(order, rotation=35, ha="right")
    ax2.set_title("Mean Normalized RGB Channel Values by Class", fontweight="bold")
    ax2.set_ylabel("Normalized Intensity [0-1]")
    ax2.legend()

    # Panel 3: HSV Saturation vs Brightness by Class (Class Centroids)
    ax3 = axes[1, 0]
    centroids = df.groupby("class_name")[["brightness", "saturation_mean", "contrast"]].mean()
    ax3.scatter(centroids["brightness"], centroids["saturation_mean"], s=140, color="#1d3557", alpha=0.85)
    for cls, row in centroids.iterrows():
        ax3.annotate(cls, (row["brightness"], row["saturation_mean"]), xytext=(4, 4), textcoords="offset points", fontsize=8.5)
    ax3.set_title("Class Centroids: Mean Brightness vs Mean Saturation", fontweight="bold")
    ax3.set_xlabel("Mean Brightness (Luminance)")
    ax3.set_ylabel("Mean Saturation (HSV S)")

    # Panel 4: Sharpness (log10 Laplacian Variance)
    ax4 = axes[1, 1]
    plot_df = df.copy()
    plot_df["log_sharpness"] = np.log10(plot_df["laplacian_var"].clip(lower=1.0))
    sns.boxplot(data=plot_df, x="class_name", y="log_sharpness", order=order, ax=ax4, color="#f4a261")
    ax4.set_title("Image Sharpness (log10 Laplacian Variance at 224x224)", fontweight="bold")
    ax4.set_xlabel("")
    ax4.set_ylabel("log10(Laplacian Var)")
    ax4.tick_params(axis="x", rotation=35)

    fig.suptitle("Phase 2 EDA — Color, Background & Image Quality Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_duplicate_and_leakage(
    near_scored_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot refined near-duplicate filtering and deduplicated class impact."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=150)

    # Panel 1: dHash <= 4 candidate verification (RGB MAE vs Cosine Sim)
    ax1 = axes[0]
    if not near_scored_df.empty:
        sample = near_scored_df.sample(min(len(near_scored_df), 2500), random_state=RANDOM_SEED)
        colors = np.where(sample["is_verified_near_dup"], "#d62728", "#457b9d")
        ax1.scatter(sample["rgb_cosine_sim"], sample["rgb_mae"], c=colors, alpha=0.45, s=14)
        ax1.set_title("dHash <= 4 Candidates: RGB Cosine vs MAE\n(Red = Verified Near-Dup, Blue = False Positive)", fontweight="bold", fontsize=10)
        ax1.set_xlabel("16x16 RGB Cosine Similarity")
        ax1.set_ylabel("16x16 RGB MAE")
    else:
        ax1.text(0.5, 0.5, "No dHash candidates", ha="center", va="center")

    # Panel 2: Verified Near-Dups by Class (Intra vs Cross)
    ax2 = axes[1]
    verified = near_scored_df[near_scored_df["is_verified_near_dup"]] if not near_scored_df.empty else near_scored_df
    if not verified.empty:
        cls_counts = verified["class_a"].value_counts()
        sns.barplot(x=cls_counts.values, y=cls_counts.index, ax=ax2, color="#e76f51")
        ax2.set_title(f"Verified Near-Duplicate Pairs by Class\n(Total Verified = {len(verified):,})", fontweight="bold", fontsize=10)
        ax2.set_xlabel("Pair Count")
    else:
        ax2.text(0.5, 0.5, "No verified near-duplicates", ha="center", va="center")
        ax2.set_title("Verified Near-Duplicate Pairs by Class", fontweight="bold", fontsize=10)

    # Panel 3: Raw Images vs Unique Clusters per Class
    ax3 = axes[2]
    raw_c = clusters_df.groupby("class_name").size()
    uniq_c = clusters_df.groupby("class_name")["cluster_id"].nunique()
    comp = pd.DataFrame({"Raw Images": raw_c, "Unique Clusters": uniq_c}).sort_values("Raw Images", ascending=True)
    comp.plot(kind="barh", ax=ax3, color=["#6d597a", "#2a9d8f"])
    ax3.set_title("Raw Image Count vs Unique Leakage Clusters", fontweight="bold", fontsize=10)
    ax3.set_xlabel("Count")

    fig.suptitle("Phase 2 EDA — Duplicate Refinement & Leakage Cluster Analysis", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_interclass_visual_comparison(
    df: pd.DataFrame,
    exact_df: pd.DataFrame,
    dataset_dir: Path,
    out_path: Path,
    seed: int = RANDOM_SEED,
) -> None:
    """Create a comparison panel highlighting cross-class conflicts and visually similar categories."""
    rng = np.random.default_rng(seed)
    groups = [
        ("Glass vs Clear Plastic", ["brown-glass", "green-glass", "white-glass", "plastic"]),
        ("Paper vs Cardboard vs Trash", ["paper", "cardboard", "trash", "metal"]),
        ("Wearables (Clothes vs Shoes)", ["clothes", "shoes", "battery", "biological"]),
    ]
    fig, axes = plt.subplots(len(groups), 4, figsize=(13, 9), dpi=140, squeeze=False)
    for r, (grp_title, cls_list) in enumerate(groups):
        for c, cls in enumerate(cls_list):
            ax = axes[r, c]
            ax.axis("off")
            sub = df[df["class_name"] == cls]
            if sub.empty:
                ax.set_title(f"{cls}\n(not present)", fontsize=8.5)
                continue
            chosen = sub.iloc[int(rng.integers(0, len(sub)))]
            with Image.open(dataset_dir / chosen["relative_path"]) as img:
                ax.imshow(ImageOps.exif_transpose(img).convert("RGB"))
            ax.set_title(f"{cls}\n({chosen['width']}x{chosen['height']}, white={chosen['white_bg_ratio']:.0%})", fontsize=8.5)
        axes[r, 0].text(
            -0.08, 0.5, grp_title, transform=axes[r, 0].transAxes,
            rotation=90, va="center", ha="right", fontsize=9.5, fontweight="bold"
        )

    fig.suptitle("Phase 2 EDA — Visually Confusable Class Groups & Background Contrast", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0.03, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _build_eda_markdown(summary: dict[str, Any], generated_files: list[str]) -> str:
    """Build comprehensive markdown report for Phase 2 EDA."""
    ds_rgb = summary["dataset_rgb_normalization"]
    dup = summary["duplicate_refinement"]
    qual = summary["quality_outliers"]

    lines = [
        "# Classification Exploratory Data Analysis (EDA) Report",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Valid Images Analyzed**: `{summary['total_valid_images']:,}`",
        "",
        "## 1. Dataset-Wide RGB & ImageNet Comparison",
        "",
        f"- **Dataset RGB Mean**: `{ds_rgb['mean']}` (ImageNet: `[0.485, 0.456, 0.406]`)",
        f"- **Dataset RGB Std**: `{ds_rgb['std']}` (ImageNet: `[0.229, 0.224, 0.225]`)",
        "- *Implication*: Because we are fine-tuning ImageNet-pretrained ResNet50 and EfficientNetB0 backbones, we should keep ImageNet channel normalization (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`) while using the higher overall dataset brightness (white studio backgrounds) as a cue for augmentation design.",
        "",
        "## 2. Per-Class Quality, White-Background & Resolution Bias",
        "",
        "| Class | Count | Unique Clusters | White-BG Median | Sharpness Median (LapVar) | Top Resolution Share |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in summary["per_class_summary"]:
        lines.append(
            f"| `{row['class_name']}` | {row['count']:,} | {row['unique_clusters']:,} | "
            f"{row['white_bg_median']:.1%} | {row['sharpness_median']:.1f} | "
            f"`{row['top_resolution']}` ({row['top_resolution_pct']:.1f}%) |"
        )

    lines.extend(
        [
            "",
            "## 3. Image Quality Outliers",
            "",
            f"- **Very Low Resolution (`min(width, height) < 150 px`)**: `{qual['low_res_lt_150px']:,}` images",
            f"- **Very Small JPEG/PNG (`< 3 KB`)**: `{qual['tiny_file_lt_3kb']:,}` images",
            f"- **Low Sharpness (`Laplacian var < 50` at 224x224)**: `{qual['low_sharpness_lt_50']:,}` images",
            f"- **High White-Background (`>= 50%` near-white pixels)**: `{qual['high_white_bg_ge_50pct']:,}` images",
            "",
            "## 4. Refined Duplicate & Data Leakage Analysis",
            "",
            f"- **Exact Byte-Level Duplicate Groups**: `{dup['exact_byte_groups']:,}` ({dup['cross_class_exact_groups']:,} cross-class)",
            f"- **Grayscale dHash `<= 4` Candidates**: `{dup['dhash_candidates']:,}` pairs",
            f"- **Verified Color-Aware Near-Duplicates (`RGB cosine >= {dup['cosine_min']} & MAE <= {dup['mae_max']}`)**: `{dup['verified_near_dup_pairs']:,}` pairs ({dup['verified_cross_class_pairs']:,} cross-class)",
            f"- **Filtered White-BG / Studio False Positives**: `{dup['filtered_false_positives']:,}` pairs",
            f"- **Connected-Component Leakage Clusters**: `{dup['total_clusters']:,}` total clusters (`{dup['multi_image_clusters']:,}` clusters with >= 2 images; `{dup['cross_class_clusters']:,}` cross-class clusters)",
            "",
            "## 5. Key Implications for Phase 3–6 Modeling",
            "",
            "1. **Group-Aware Stratified Splitting Mandatory**: Splitting by `cluster_id` ensures exact and verified near-duplicate copies never straddle Train / Validation / Test.",
            "2. **Resolve Cross-Class Conflicts**: Exact cross-class duplicates (`metal`/`white-glass`, `plastic`/`white-glass`) and cross-class near-duplicate clusters must be cleaned/excluded before splitting.",
            "3. **Mitigate Source/Resolution Bias**: Strong resolution signatures (e.g., `400x533` in `clothes` vs `512x384` in TrashNet classes) require consistent resizing + random resized crop + color jitter during training.",
            "4. **Address 8.77x Class Imbalance**: Use class-weighted loss (`1 / count^alpha` or inverse frequency normalized) and evaluate primarily via **Macro F1-Score** and per-class Recall/Precision.",
            "",
            "## 6. Generated Artifacts",
            "",
        ]
    )
    for fpath in generated_files:
        lines.append(f"- `{fpath}`")
    return "\n".join(lines) + "\n"


def run_classification_eda(config: EDAConfig | None = None) -> dict[str, Any]:
    """Execute Phase 2 EDA using Phase 1 audit outputs without altering the raw dataset."""
    cfg = config or EDAConfig()
    ensure_dir(cfg.output_dir)
    ensure_dir(cfg.viz_dir)

    inv_path = cfg.audit_dir / "dataset_inventory.csv"
    exact_path = cfg.audit_dir / "exact_duplicates.csv"
    near_path = cfg.audit_dir / "potential_duplicates.csv"
    if not inv_path.exists():
        raise FileNotFoundError(f"Phase 1 audit inventory missing: {inv_path}. Run Phase 1 audit first.")

    inv_df = pd.read_csv(inv_path)
    exact_df = pd.read_csv(exact_path) if exact_path.exists() else pd.DataFrame()
    near_df = pd.read_csv(near_path) if near_path.exists() else pd.DataFrame()

    df_metrics, thumb_map = extract_all_image_metrics(inv_df, cfg.dataset_dir, max_workers=cfg.max_workers)
    near_scored_df = refine_near_duplicates(
        near_df, thumb_map, cosine_min=cfg.rgb_near_dup_cosine_min, mae_max=cfg.rgb_near_dup_mae_max
    )
    clusters_df = build_leakage_clusters(inv_df, exact_df, near_scored_df)

    # Save tabular artifacts
    metrics_csv = cfg.output_dir / "eda_image_metrics.csv"
    near_csv = cfg.output_dir / "verified_near_duplicates.csv"
    clusters_csv = cfg.output_dir / "leakage_clusters.csv"
    summary_json = cfg.output_dir / "eda_summary.json"
    report_md = cfg.output_dir / "eda_report.md"

    df_metrics.to_csv(metrics_csv, index=False)
    near_scored_df.to_csv(near_csv, index=False)
    clusters_df.to_csv(clusters_csv, index=False)

    # Save visualizations
    viz_bias = cfg.viz_dir / "02_per_class_dimensions_and_bias.png"
    viz_color = cfg.viz_dir / "02_color_and_background_analysis.png"
    viz_leak = cfg.viz_dir / "02_duplicate_and_leakage_analysis.png"
    viz_comp = cfg.viz_dir / "02_interclass_visual_comparison.png"

    _plot_dimensions_and_bias(df_metrics, viz_bias)
    _plot_color_and_background(df_metrics, viz_color)
    _plot_duplicate_and_leakage(near_scored_df, clusters_df, viz_leak)
    _plot_interclass_visual_comparison(df_metrics, exact_df, cfg.dataset_dir, viz_comp, seed=cfg.random_seed)

    # Per-class summary
    df_metrics["res_str"] = df_metrics["width"].astype(int).astype(str) + "x" + df_metrics["height"].astype(int).astype(str)
    per_class_summary: list[dict[str, Any]] = []
    for cls in sorted(df_metrics["class_name"].unique()):
        sub = df_metrics[df_metrics["class_name"] == cls]
        csub = clusters_df[clusters_df["class_name"] == cls]
        top_res_vc = sub["res_str"].value_counts()
        top_res = str(top_res_vc.index[0])
        top_res_pct = round(float(top_res_vc.iloc[0] / len(sub) * 100.0), 2)
        per_class_summary.append(
            {
                "class_name": cls,
                "count": int(len(sub)),
                "unique_clusters": int(csub["cluster_id"].nunique()),
                "white_bg_median": round(float(sub["white_bg_ratio"].median()), 4),
                "brightness_mean": round(float(sub["brightness"].mean()), 4),
                "saturation_mean": round(float(sub["saturation_mean"].mean()), 4),
                "sharpness_median": round(float(sub["laplacian_var"].median()), 2),
                "top_resolution": top_res,
                "top_resolution_pct": top_res_pct,
            }
        )

    verified_only = near_scored_df[near_scored_df["is_verified_near_dup"]] if not near_scored_df.empty else near_scored_df
    cluster_sizes = clusters_df.groupby("cluster_id")["cluster_size"].first()
    cross_clusters = clusters_df.groupby("cluster_id")["is_cross_class_cluster"].first()

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_valid_images": int(len(df_metrics)),
        "dataset_rgb_normalization": {
            "mean": [
                round(float(df_metrics["r_mean"].mean()), 4),
                round(float(df_metrics["g_mean"].mean()), 4),
                round(float(df_metrics["b_mean"].mean()), 4),
            ],
            "std": [
                round(float(df_metrics["r_std"].mean()), 4),
                round(float(df_metrics["g_std"].mean()), 4),
                round(float(df_metrics["b_std"].mean()), 4),
            ],
        },
        "quality_outliers": {
            "low_res_lt_150px": int((df_metrics[["width", "height"]].min(axis=1) < 150).sum()),
            "tiny_file_lt_3kb": int((df_metrics["file_size_bytes"] < 3072).sum()),
            "low_sharpness_lt_50": int((df_metrics["laplacian_var"] < 50.0).sum()),
            "high_white_bg_ge_50pct": int((df_metrics["white_bg_ratio"] >= 0.5).sum()),
        },
        "duplicate_refinement": {
            "exact_byte_groups": int(exact_df["group_id"].nunique()) if not exact_df.empty else 0,
            "cross_class_exact_groups": int(exact_df.groupby("group_id")["is_cross_class"].first().sum())
            if not exact_df.empty
            else 0,
            "dhash_candidates": int(len(near_scored_df)),
            "cosine_min": cfg.rgb_near_dup_cosine_min,
            "mae_max": cfg.rgb_near_dup_mae_max,
            "verified_near_dup_pairs": int(len(verified_only)),
            "verified_cross_class_pairs": int(verified_only["is_cross_class"].sum()) if not verified_only.empty else 0,
            "filtered_false_positives": int(len(near_scored_df) - len(verified_only)),
            "total_clusters": int(len(cluster_sizes)),
            "multi_image_clusters": int((cluster_sizes > 1).sum()),
            "cross_class_clusters": int(cross_clusters.sum()),
        },
        "per_class_summary": per_class_summary,
    }

    generated = [
        str(metrics_csv),
        str(near_csv),
        str(clusters_csv),
        str(summary_json),
        str(report_md),
        str(viz_bias),
        str(viz_color),
        str(viz_leak),
        str(viz_comp),
    ]
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_md.write_text(_build_eda_markdown(summary, generated), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_classification_eda()
    print(
        f"EDA complete: {res['total_valid_images']} images analyzed, "
        f"{res['duplicate_refinement']['verified_near_dup_pairs']} verified near-dup pairs, "
        f"{res['duplicate_refinement']['total_clusters']} leakage clusters."
    )
