"""YOLO11n and YOLO11s training, evaluation, and comparison on TACO-YOLO."""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from src.utils.config import (
    DETECTION_MODELS_DIR,
    DETECTION_TRAINING_RESULTS_DIR,
    RANDOM_SEED,
    TACO_YOLO_DATASET_DIR,
    ensure_dir,
)

MODEL_WEIGHTS: dict[str, str] = {
    "yolo11n": "yolo11n.pt",
    "yolo11s": "yolo11s.pt",
}


@dataclass(frozen=True)
class YoloTrainConfig:
    model_name: str
    weights: str
    data_yaml: Path = TACO_YOLO_DATASET_DIR / "data.yaml"
    models_dir: Path = DETECTION_MODELS_DIR
    results_dir: Path = DETECTION_TRAINING_RESULTS_DIR
    imgsz: int = 640
    epochs: int = 100
    batch: int = 8
    device: int | str = 0
    workers: int = 2
    seed: int = RANDOM_SEED
    patience: int = 20
    pretrained: bool = True
    deterministic: bool = True


def load_dataset_config(data_yaml: Path) -> dict[str, Any]:
    """Load and validate YOLO dataset YAML configuration."""
    if not data_yaml.is_file():
        raise FileNotFoundError(f"YOLO data.yaml not found: {data_yaml}")
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    for key in ("path", "train", "val", "test", "nc", "names"):
        if key not in cfg:
            raise ValueError(f"data.yaml missing required key: {key}")
    if len(cfg["names"]) != int(cfg["nc"]):
        raise ValueError(f"data.yaml nc={cfg['nc']} does not match len(names)={len(cfg['names'])}")
    return cfg


def count_split_ground_truth(labels_dir: Path) -> tuple[Counter[int], Counter[int]]:
    """Count ground-truth instances and images per class ID from YOLO label files."""
    instances: Counter[int] = Counter()
    images_per_class: Counter[int] = Counter()
    for lbl_file in sorted(labels_dir.rglob("*.txt")):
        seen_in_img: set[int] = set()
        for line in lbl_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls_id = int(line.split()[0])
            instances[cls_id] += 1
            seen_in_img.add(cls_id)
        for cls_id in seen_in_img:
            images_per_class[cls_id] += 1
    return instances, images_per_class


def build_per_class_table(
    names: dict[int, str] | list[str],
    gt_instances: Counter[int],
    gt_images: Counter[int],
    pred_instances: Counter[int],
    ap50_by_class: dict[int, float],
    ap50_95_by_class: dict[int, float],
) -> pd.DataFrame:
    """Build a complete per-class evaluation table including zero-support classes."""
    name_map = {i: n for i, n in enumerate(names)} if isinstance(names, list) else {int(k): v for k, v in names.items()}
    rows: list[dict[str, Any]] = []
    for cls_id in sorted(name_map):
        gt_n = int(gt_instances.get(cls_id, 0))
        pred_n = int(pred_instances.get(cls_id, 0))
        if gt_n > 0:
            status = "has_test_support"
        elif pred_n > 0:
            status = "no_test_samples_with_predictions"
        else:
            status = "no_test_samples_no_predictions"
        rows.append(
            {
                "class_id": cls_id,
                "class_name": name_map[cls_id],
                "support_status": status,
                "test_gt_instances": gt_n,
                "test_gt_images": int(gt_images.get(cls_id, 0)),
                "test_pred_instances": pred_n,
                "ap50": ap50_by_class.get(cls_id),
                "ap50_95": ap50_95_by_class.get(cls_id),
            }
        )
    return pd.DataFrame(rows)


def compare_model_results(summaries: list[dict[str, Any]]) -> pd.DataFrame:
    """Create a structured comparison table from trained model evaluation summaries."""
    rows: list[dict[str, Any]] = []
    for item in summaries:
        test = item["test_metrics"]
        val = item["val_metrics"]
        rows.append(
            {
                "model": item["model_name"],
                "best_checkpoint": item["best_checkpoint"],
                "val_map50": round(float(val["map50"]), 6),
                "val_map50_95": round(float(val["map50_95"]), 6),
                "test_map50": round(float(test["map50"]), 6),
                "test_map50_95": round(float(test["map50_95"]), 6),
                "test_precision": round(float(test["precision"]), 6),
                "test_recall": round(float(test["recall"]), 6),
                "inference_ms_per_image": round(float(test["inference_ms"]), 3),
                "model_size_mb": round(float(item["model_size_mb"]), 2),
                "parameters": int(item["parameters"]),
                "training_duration_sec": round(float(item["training_duration_sec"]), 2),
                "batch_size_used": int(item["batch_size_used"]),
                "epochs_completed": int(item["epochs_completed"]),
            }
        )
    return pd.DataFrame(rows)


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in msg or "cuda error: out of memory" in msg


def _extract_val_metrics(val_res: Any) -> dict[str, Any]:
    ap_class_index = [int(i) for i in getattr(val_res.box, "ap_class_index", [])]
    ap50_arr = getattr(val_res.box, "ap50", [])
    ap_arr = getattr(val_res.box, "ap", [])
    ap50_by_class = {cls_idx: float(ap50_arr[pos]) for pos, cls_idx in enumerate(ap_class_index) if pos < len(ap50_arr)}
    ap50_95_by_class = {cls_idx: float(ap_arr[pos]) for pos, cls_idx in enumerate(ap_class_index) if pos < len(ap_arr)}
    speed = getattr(val_res, "speed", {}) or {}
    return {
        "map50": float(val_res.box.map50),
        "map50_95": float(val_res.box.map),
        "precision": float(val_res.box.mp),
        "recall": float(val_res.box.mr),
        "inference_ms": float(speed.get("inference", 0.0)),
        "preprocess_ms": float(speed.get("preprocess", 0.0)),
        "postprocess_ms": float(speed.get("postprocess", 0.0)),
        "ap50_by_class": ap50_by_class,
        "ap50_95_by_class": ap50_95_by_class,
    }


def train_and_evaluate_model(cfg: YoloTrainConfig) -> dict[str, Any]:
    """Train a single YOLO11 model with OOM fallback, then evaluate on val and test."""
    from ultralytics import YOLO

    dataset_cfg = load_dataset_config(cfg.data_yaml)
    ensure_dir(cfg.models_dir)
    ensure_dir(cfg.results_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for YOLO11 training; CPU fallback is disabled.")

    failed_runs: list[dict[str, Any]] = []
    batch = cfg.batch
    run_name = cfg.model_name
    train_duration = 0.0

    while batch >= 2:
        try:
            model = YOLO(cfg.weights)
            start = time.perf_counter()
            model.train(
                data=str(cfg.data_yaml),
                imgsz=cfg.imgsz,
                epochs=cfg.epochs,
                batch=batch,
                device=cfg.device,
                workers=cfg.workers,
                seed=cfg.seed,
                patience=cfg.patience,
                pretrained=cfg.pretrained,
                deterministic=cfg.deterministic,
                project=str(cfg.models_dir),
                name=run_name,
                exist_ok=True,
                plots=True,
            )
            train_duration = time.perf_counter() - start
            break
        except Exception as exc:
            if not _is_cuda_oom(exc) or batch == 2:
                raise
            failed_dir = cfg.models_dir / f"{cfg.model_name}_failed_b{batch}"
            target_dir = cfg.models_dir / run_name
            if target_dir.exists() and not failed_dir.exists():
                target_dir.rename(failed_dir)
            failed_runs.append({"batch": batch, "error": str(exc), "preserved_dir": str(failed_dir)})
            batch = max(2, batch // 2)
            gc.collect()
            torch.cuda.empty_cache()

    exp_dir = cfg.models_dir / run_name
    best_pt = exp_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Expected best checkpoint not found: {best_pt}")

    results_csv = exp_dir / "results.csv"
    epochs_completed = len(pd.read_csv(results_csv)) if results_csv.is_file() else cfg.epochs

    best_model = YOLO(str(best_pt))
    params = sum(p.numel() for p in best_model.model.parameters())
    model_size_mb = best_pt.stat().st_size / (1024.0 * 1024.0)

    val_res = best_model.val(
        data=str(cfg.data_yaml),
        split="val",
        imgsz=cfg.imgsz,
        batch=batch,
        device=cfg.device,
        workers=cfg.workers,
        project=str(cfg.models_dir),
        name=f"{cfg.model_name}_val_eval",
        exist_ok=True,
        plots=True,
    )
    val_metrics = _extract_val_metrics(val_res)

    test_res = best_model.val(
        data=str(cfg.data_yaml),
        split="test",
        imgsz=cfg.imgsz,
        batch=batch,
        device=cfg.device,
        workers=cfg.workers,
        project=str(cfg.models_dir),
        name=f"{cfg.model_name}_test_eval",
        exist_ok=True,
        plots=True,
    )
    test_metrics = _extract_val_metrics(test_res)

    dataset_root = Path(dataset_cfg["path"])
    test_images_dir = dataset_root / dataset_cfg["test"]
    test_labels_dir = dataset_root / str(dataset_cfg["test"]).replace("images", "labels")
    gt_instances, gt_images = count_split_ground_truth(test_labels_dir)

    test_image_paths = sorted(test_images_dir.rglob("*.jpg"))
    pred_instances: Counter[int] = Counter()
    pred_save_dir = cfg.models_dir / f"{cfg.model_name}_test_predictions"
    for idx, img_path in enumerate(test_image_paths):
        save_vis = idx < 12
        preds = best_model.predict(
            source=str(img_path),
            imgsz=cfg.imgsz,
            conf=0.25,
            device=cfg.device,
            save=save_vis,
            project=str(cfg.models_dir),
            name=f"{cfg.model_name}_test_predictions",
            exist_ok=True,
            verbose=False,
        )
        for pred in preds:
            if pred.boxes is not None and pred.boxes.cls is not None:
                for cls_val in pred.boxes.cls.tolist():
                    pred_instances[int(cls_val)] += 1

    per_class_df = build_per_class_table(
        dataset_cfg["names"],
        gt_instances,
        gt_images,
        pred_instances,
        test_metrics["ap50_by_class"],
        test_metrics["ap50_95_by_class"],
    )
    per_class_csv = cfg.results_dir / f"{cfg.model_name}_per_class_test_metrics.csv"
    per_class_df.to_csv(per_class_csv, index=False)

    summary = {
        "model_name": cfg.model_name,
        "weights": cfg.weights,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "batch_size_used": batch,
        "epochs_completed": epochs_completed,
        "training_duration_sec": round(train_duration, 2),
        "best_checkpoint": str(best_pt),
        "last_checkpoint": str(exp_dir / "weights" / "last.pt"),
        "prediction_visualizations_dir": str(pred_save_dir),
        "per_class_test_csv": str(per_class_csv),
        "model_size_mb": round(model_size_mb, 3),
        "parameters": int(params),
        "failed_runs": failed_runs,
        "val_metrics": {k: v for k, v in val_metrics.items() if not k.endswith("_by_class")},
        "test_metrics": {k: v for k, v in test_metrics.items() if not k.endswith("_by_class")},
        "test_class_support_breakdown": per_class_df["support_status"].value_counts().to_dict(),
    }
    (cfg.results_dir / f"{cfg.model_name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def write_training_reports(summaries: list[dict[str, Any]], results_dir: Path) -> dict[str, Any]:
    """Save comparison CSV/JSON, training summary JSON, and Markdown report."""
    ensure_dir(results_dir)
    comp_df = compare_model_results(summaries)
    comp_df.to_csv(results_dir / "model_comparison.csv", index=False)
    comp_records = comp_df.to_dict(orient="records")
    (results_dir / "model_comparison.json").write_text(json.dumps(comp_records, indent=2), encoding="utf-8")

    best_row = max(comp_records, key=lambda r: (r["test_map50_95"], r["test_map50"]))
    env = {
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0,
    }
    full_summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": env,
        "selected_model": best_row["model"],
        "models": summaries,
    }
    (results_dir / "training_summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    lines = [
        "# TACO YOLO11 Training & Evaluation Report",
        "",
        "## Environment",
        "",
        f"- **PyTorch**: `{env['pytorch_version']}`",
        f"- **GPU**: `{env['gpu_name']}` (`{env['vram_gb']} GB` VRAM)",
        "",
        "## Model Comparison (Held-Out Test Set)",
        "",
        "| Model | Val mAP50 | Val mAP50-95 | Test mAP50 | Test mAP50-95 | Precision | Recall | Inference (ms/img) | Size (MB) | Params | Train Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comp_records:
        lines.append(
            f"| {r['model']} | {r['val_map50']:.4f} | {r['val_map50_95']:.4f} | {r['test_map50']:.4f} | "
            f"{r['test_map50_95']:.4f} | {r['test_precision']:.4f} | {r['test_recall']:.4f} | "
            f"{r['inference_ms_per_image']:.2f} | {r['model_size_mb']:.2f} | {r['parameters']:,} | {r['training_duration_sec']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Selection",
            "",
            f"- **Selected model**: `{best_row['model']}` (highest held-out test mAP50-95: `{best_row['test_map50_95']:.4f}`).",
            "- See `<model>_per_class_test_metrics.csv` for per-class AP and zero-support / prediction-only class breakdowns.",
        ]
    )
    (results_dir / "training_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return full_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate YOLO11n and YOLO11s on TACO-YOLO.")
    parser.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s"], choices=list(MODEL_WEIGHTS))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    summaries = []
    for name in args.models:
        cfg = YoloTrainConfig(model_name=name, weights=MODEL_WEIGHTS[name], epochs=args.epochs, batch=args.batch)
        summaries.append(train_and_evaluate_model(cfg))
    summary = write_training_reports(summaries, DETECTION_TRAINING_RESULTS_DIR)
    print(json.dumps({"selected_model": summary["selected_model"], "models": [m["model_name"] for m in summaries]}, indent=2))


if __name__ == "__main__":
    main()
