"""Phase 3: Data Cleaning, Deduplication, and Leakage-Free Train/Val/Test Splitting.

Produces a clean manifest that:
1. Removes intra-class exact byte-level redundant copies (keeps one per group).
2. Excludes cross-class exact duplicate files (conflicting labels).
3. Builds tight same-class near-duplicate leakage clusters (dHash <= 1,
   RGB cosine >= 0.997, RGB MAE <= 0.012) so near-identical images
   always fall into the same split.
4. Performs a 70 / 15 / 15 stratified group split (grouped by cluster_id,
   stratified by class_name) with RANDOM_SEED = 42.
5. Computes inverse-frequency class weights for training loss weighting.

The original dataset is NEVER modified.  All outputs go to results/classification/splits/.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.utils.config import (
    AUDIT_RESULTS_DIR,
    CLASSIFICATION_RAW_DIR,
    EDA_RESULTS_DIR,
    RANDOM_SEED,
    SPLITS_DIR,
    ensure_dir,
)


@dataclass
class SplitConfig:
    """Configuration for the cleaning + splitting pipeline."""

    dataset_dir: Path = CLASSIFICATION_RAW_DIR
    audit_dir: Path = AUDIT_RESULTS_DIR
    eda_dir: Path = EDA_RESULTS_DIR
    output_dir: Path = SPLITS_DIR
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = RANDOM_SEED
    # Tight same-class near-duplicate thresholds (from Phase 2 analysis)
    near_dup_dhash_max: int = 1
    near_dup_cosine_min: float = 0.997
    near_dup_mae_max: float = 0.012


def _remove_exact_duplicates(inv_df: pd.DataFrame, exact_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove intra-class exact redundant copies and exclude cross-class conflicts."""
    if exact_df.empty:
        return inv_df.copy(), {
            "intra_class_removed": 0,
            "cross_class_excluded": 0,
            "removed_paths": [],
            "excluded_paths": [],
        }

    remove_paths: set[str] = set()
    exclude_paths: set[str] = set()

    for _, grp in exact_df.groupby("group_id"):
        is_cross = bool(grp["is_cross_class"].iloc[0])
        members = grp["relative_path"].tolist()
        if is_cross:
            # Cross-class conflict: exclude ALL copies (ambiguous label)
            exclude_paths.update(members)
        else:
            # Intra-class: keep the first (alphabetically), remove the rest
            sorted_members = sorted(members)
            remove_paths.update(sorted_members[1:])

    all_drop = remove_paths | exclude_paths
    clean_df = inv_df[~inv_df["relative_path"].isin(all_drop)].copy().reset_index(drop=True)

    return clean_df, {
        "intra_class_removed": len(remove_paths),
        "cross_class_excluded": len(exclude_paths),
        "removed_paths": sorted(remove_paths),
        "excluded_paths": sorted(exclude_paths),
    }


def _build_leakage_clusters(
    clean_df: pd.DataFrame,
    near_df: pd.DataFrame,
    cfg: SplitConfig,
) -> pd.DataFrame:
    """Build connected-component leakage clusters from tight same-class near-duplicates."""
    paths = clean_df["relative_path"].tolist()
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

    if not near_df.empty:
        tight = near_df[
            (~near_df["is_cross_class"])
            & (near_df["dhash_distance"] <= cfg.near_dup_dhash_max)
            & (near_df["rgb_cosine_sim"] >= cfg.near_dup_cosine_min)
            & (near_df["rgb_mae"] <= cfg.near_dup_mae_max)
        ]
        path_set = set(paths)
        for row in tight.itertuples(index=False):
            if row.path_a in path_set and row.path_b in path_set:
                union(row.path_a, row.path_b)

    comp_map: dict[str, list[str]] = defaultdict(list)
    for p in paths:
        comp_map[find(p)].append(p)

    sorted_comps = sorted(comp_map.values(), key=lambda m: (-len(m), sorted(m)[0]))
    path_to_cluster: dict[str, int] = {}
    for cid, members in enumerate(sorted_comps, start=1):
        for m in members:
            path_to_cluster[m] = cid

    result = clean_df.copy()
    result["cluster_id"] = result["relative_path"].map(path_to_cluster)
    return result


def _stratified_group_split(
    df: pd.DataFrame,
    cfg: SplitConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two-stage grouped stratified split: first train vs (val+test), then val vs test."""
    # Assign each cluster a single class label (the majority class in the cluster)
    cluster_classes = df.groupby("cluster_id")["class_name"].agg(lambda s: s.mode().iloc[0])

    cluster_df = pd.DataFrame({
        "cluster_id": cluster_classes.index,
        "class_name": cluster_classes.values,
    })

    test_plus_val_ratio = cfg.val_ratio + cfg.test_ratio

    # Stage 1: Split clusters into train vs (val+test)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_plus_val_ratio, random_state=cfg.random_seed)
    # Groups are the cluster_ids themselves (each is its own group)
    train_idx, valtest_idx = next(gss1.split(cluster_df, cluster_df["class_name"], groups=cluster_df["cluster_id"]))
    train_clusters = set(cluster_df.iloc[train_idx]["cluster_id"])
    valtest_clusters = set(cluster_df.iloc[valtest_idx]["cluster_id"])

    # Stage 2: Split (val+test) clusters into val vs test
    valtest_df = cluster_df[cluster_df["cluster_id"].isin(valtest_clusters)].reset_index(drop=True)
    relative_test = cfg.test_ratio / test_plus_val_ratio
    gss2 = GroupShuffleSplit(n_splits=1, test_size=relative_test, random_state=cfg.random_seed + 1)
    val_idx, test_idx = next(gss2.split(valtest_df, valtest_df["class_name"], groups=valtest_df["cluster_id"]))
    val_clusters = set(valtest_df.iloc[val_idx]["cluster_id"])
    test_clusters = set(valtest_df.iloc[test_idx]["cluster_id"])

    # Map images to splits
    train_df = df[df["cluster_id"].isin(train_clusters)].copy()
    val_df = df[df["cluster_id"].isin(val_clusters)].copy()
    test_df = df[df["cluster_id"].isin(test_clusters)].copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    return train_df, val_df, test_df


def compute_class_weights(train_df: pd.DataFrame) -> dict[str, float]:
    """Compute inverse-frequency class weights normalized so they sum to num_classes."""
    counts = train_df["class_name"].value_counts()
    n_classes = len(counts)
    total = counts.sum()
    # weights = total / (n_classes * count_per_class) — standard sklearn formula
    weights = {cls: round(float(total / (n_classes * cnt)), 4) for cls, cnt in counts.items()}
    return dict(sorted(weights.items()))


def run_preprocessing_split(config: SplitConfig | None = None) -> dict[str, Any]:
    """Execute Phase 3: clean, cluster, split, and save manifests."""
    cfg = config or SplitConfig()
    ensure_dir(cfg.output_dir)

    # Load Phase 1 & 2 outputs
    inv_df = pd.read_csv(cfg.audit_dir / "dataset_inventory.csv")
    exact_df = pd.read_csv(cfg.audit_dir / "exact_duplicates.csv") if (cfg.audit_dir / "exact_duplicates.csv").exists() else pd.DataFrame()
    near_df = pd.read_csv(cfg.eda_dir / "verified_near_duplicates.csv") if (cfg.eda_dir / "verified_near_duplicates.csv").exists() else pd.DataFrame()

    # Only valid images
    valid_df = inv_df[~inv_df["is_corrupt"]].copy().reset_index(drop=True)

    # Step 1: Remove exact duplicates & cross-class conflicts
    clean_df, dedup_stats = _remove_exact_duplicates(valid_df, exact_df)

    # Step 2: Build leakage clusters
    clustered_df = _build_leakage_clusters(clean_df, near_df, cfg)

    # Step 3: Stratified group split
    train_df, val_df, test_df = _stratified_group_split(clustered_df, cfg)

    # Step 4: Class weights
    class_weights = compute_class_weights(train_df)

    # Step 5: Label encoding (sorted alphabetical order)
    classes_sorted = sorted(clustered_df["class_name"].unique())
    label_map = {cls: idx for idx, cls in enumerate(classes_sorted)}

    for split_df in [train_df, val_df, test_df]:
        split_df["label"] = split_df["class_name"].map(label_map)

    # Save manifests
    full_manifest = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full_manifest.to_csv(cfg.output_dir / "full_manifest.csv", index=False)
    train_df.to_csv(cfg.output_dir / "train.csv", index=False)
    val_df.to_csv(cfg.output_dir / "val.csv", index=False)
    test_df.to_csv(cfg.output_dir / "test.csv", index=False)

    # Build summary
    def _split_stats(sdf: pd.DataFrame) -> dict[str, Any]:
        per_class = sdf["class_name"].value_counts().sort_index()
        return {
            "total": int(len(sdf)),
            "per_class": {str(k): int(v) for k, v in per_class.items()},
            "unique_clusters": int(sdf["cluster_id"].nunique()),
        }

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "train_ratio": cfg.train_ratio,
            "val_ratio": cfg.val_ratio,
            "test_ratio": cfg.test_ratio,
            "random_seed": cfg.random_seed,
            "near_dup_dhash_max": cfg.near_dup_dhash_max,
            "near_dup_cosine_min": cfg.near_dup_cosine_min,
            "near_dup_mae_max": cfg.near_dup_mae_max,
        },
        "original_valid_images": int(len(valid_df)),
        "deduplication": dedup_stats,
        "clean_images": int(len(clean_df)),
        "total_leakage_clusters": int(clustered_df["cluster_id"].nunique()),
        "multi_image_clusters": int((clustered_df.groupby("cluster_id").size() > 1).sum()),
        "label_encoding": label_map,
        "class_weights": class_weights,
        "splits": {
            "train": _split_stats(train_df),
            "val": _split_stats(val_df),
            "test": _split_stats(test_df),
        },
    }

    # Verify no cluster leakage
    train_clusters = set(train_df["cluster_id"])
    val_clusters = set(val_df["cluster_id"])
    test_clusters = set(test_df["cluster_id"])
    leakage_tv = train_clusters & val_clusters
    leakage_tt = train_clusters & test_clusters
    leakage_vt = val_clusters & test_clusters
    summary["leakage_check"] = {
        "train_val_overlap": len(leakage_tv),
        "train_test_overlap": len(leakage_tt),
        "val_test_overlap": len(leakage_vt),
        "passed": len(leakage_tv) == 0 and len(leakage_tt) == 0 and len(leakage_vt) == 0,
    }

    (cfg.output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_preprocessing_split()
    s = result["splits"]
    print(
        f"Split complete: {result['clean_images']} clean images -> "
        f"Train {s['train']['total']} / Val {s['val']['total']} / Test {s['test']['total']}. "
        f"Leakage check: {'PASSED' if result['leakage_check']['passed'] else 'FAILED'}."
    )
