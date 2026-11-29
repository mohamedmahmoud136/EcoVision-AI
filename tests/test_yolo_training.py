import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from src.detection.train_yolo import (
    YoloTrainConfig,
    build_per_class_table,
    compare_model_results,
    load_dataset_config,
)


def test_load_dataset_config_validates_yaml(tmp_path: Path) -> None:
    yaml_path = tmp_path / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(tmp_path),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "nc": 2,
                "names": {0: "Bottle", 1: "Can"},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_dataset_config(yaml_path)
    assert cfg["nc"] == 2
    assert cfg["names"][0] == "Bottle"

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(yaml.safe_dump({"path": str(tmp_path), "nc": 2, "names": {0: "Bottle"}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset_config(bad_yaml)


def test_yolo_train_config_defaults() -> None:
    cfg = YoloTrainConfig(model_name="yolo11n", weights="yolo11n.pt")
    assert cfg.imgsz == 640
    assert cfg.epochs == 100
    assert cfg.batch == 8
    assert cfg.seed == 42
    assert cfg.patience == 20
    assert cfg.pretrained is True


def test_per_class_table_distinguishes_zero_support_and_prediction_only() -> None:
    df = build_per_class_table(
        names={0: "Bottle", 1: "Unused", 2: "PhantomPred"},
        gt_instances=Counter({0: 5}),
        gt_images=Counter({0: 2}),
        pred_instances=Counter({0: 4, 2: 3}),
        ap50_by_class={0: 0.75},
        ap50_95_by_class={0: 0.55},
    )
    statuses = dict(zip(df["class_name"], df["support_status"]))
    assert statuses["Bottle"] == "has_test_support"
    assert statuses["Unused"] == "no_test_samples_no_predictions"
    assert statuses["PhantomPred"] == "no_test_samples_with_predictions"


def test_compare_model_results_and_checkpoint_loading(tmp_path: Path) -> None:
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"weights")
    summaries = [
        {
            "model_name": "yolo11n",
            "best_checkpoint": str(ckpt),
            "model_size_mb": 5.4,
            "parameters": 2_600_000,
            "training_duration_sec": 120.5,
            "batch_size_used": 8,
            "epochs_completed": 50,
            "val_metrics": {"map50": 0.31, "map50_95": 0.21},
            "test_metrics": {"map50": 0.30, "map50_95": 0.20, "precision": 0.41, "recall": 0.28, "inference_ms": 2.1},
        },
        {
            "model_name": "yolo11s",
            "best_checkpoint": str(ckpt),
            "model_size_mb": 18.2,
            "parameters": 9_400_000,
            "training_duration_sec": 210.0,
            "batch_size_used": 8,
            "epochs_completed": 55,
            "val_metrics": {"map50": 0.36, "map50_95": 0.25},
            "test_metrics": {"map50": 0.35, "map50_95": 0.24, "precision": 0.45, "recall": 0.32, "inference_ms": 3.4},
        },
    ]
    df = compare_model_results(summaries)
    assert list(df["model"]) == ["yolo11n", "yolo11s"]
    assert df.loc[1, "test_map50_95"] > df.loc[0, "test_map50_95"]
    assert Path(df.loc[0, "best_checkpoint"]).is_file()
