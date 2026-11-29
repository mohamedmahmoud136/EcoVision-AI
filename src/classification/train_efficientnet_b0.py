"""Train and evaluate ImageNet-pretrained EfficientNetB0 on the same splits."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from src.classification.datasets import DataConfig, create_dataloaders
from src.utils.config import MODELS_DIR, RANDOM_SEED, SPLITS_DIR, ensure_dir


@dataclass
class EfficientNetB0Config:
    """Training configuration matched to the ResNet50 experiment."""

    splits_dir: Path = SPLITS_DIR
    output_dir: Path = MODELS_DIR / "classification"
    input_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    head_epochs: int = 4
    finetune_epochs: int = 8
    patience: int = 3
    head_learning_rate: float = 1e-3
    finetune_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    random_seed: int = RANDOM_SEED
    pretrained: bool = True
    use_amp: bool = True


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_model(num_classes: int, pretrained: bool) -> nn.Module:
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def _set_phase(model: nn.Module, phase: str) -> list[nn.Parameter]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    if phase == "finetune":
        for parameter in model.features[-1].parameters():
            parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _run_epoch(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    criterion: nn.Module,
    use_amp: bool,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    phase: str = "validate",
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    if training:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d) and (
                phase == "head" or not any(parameter.requires_grad for parameter in module.parameters())
            ):
                module.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    grad_context = torch.enable_grad() if training else torch.inference_mode()
    with grad_context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.inference_mode()
def _evaluate_test(
    model: nn.Module,
    loader: Any,
    device: torch.device,
    class_names: list[str],
    use_amp: bool,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    forward_seconds = 0.0
    n_images = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_seconds += time.perf_counter() - started
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
        n_images += len(labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    metrics = {
        "accuracy": float(report["accuracy"]),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_precision": float(report["weighted avg"]["precision"]),
        "weighted_recall": float(report["weighted avg"]["recall"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "test_images": int(n_images),
        "model_forward_ms_per_image": float(forward_seconds * 1000 / max(n_images, 1)),
        "classification_report": report,
    }
    return metrics, pd.DataFrame(report).T, pd.DataFrame(matrix, index=class_names, columns=class_names)


def _save_curves(history: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)
    axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="Train")
    axes[0].plot(history["epoch"], history["val_loss"], marker="o", label="Validation")
    axes[0].set(title="EfficientNetB0 Loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_accuracy"], marker="o", label="Train")
    axes[1].plot(history["epoch"], history["val_accuracy"], marker="o", label="Validation")
    axes[1].set(title="EfficientNetB0 Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _write_report(metrics: dict[str, Any], cfg: EfficientNetB0Config, path: Path) -> None:
    report = metrics["classification_report"]
    class_rows = [
        f"| {name} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} | {int(row['support'])} |"
        for name, row in report.items()
        if name not in {"accuracy", "macro avg", "weighted avg"} and isinstance(row, dict)
    ]
    config_json = {**asdict(cfg), "splits_dir": str(cfg.splits_dir), "output_dir": str(cfg.output_dir)}
    lines = [
        "# EfficientNetB0 Classification Results", "", "## Run summary", "",
        f"- Device: {metrics['device']} (CUDA {metrics['cuda_version']})",
        f"- Best validation accuracy: {metrics['best_validation_accuracy']:.4f} (epoch {metrics['best_checkpoint_epoch']}, {metrics['best_checkpoint_phase']})",
        f"- Test accuracy: {metrics['accuracy']:.4f}",
        f"- Test macro precision / recall / F1: {metrics['macro_precision']:.4f} / {metrics['macro_recall']:.4f} / {metrics['macro_f1']:.4f}",
        f"- Test weighted F1: {metrics['weighted_f1']:.4f}",
        f"- Model forward latency: {metrics['model_forward_ms_per_image']:.3f} ms/image",
        f"- Checkpoint size: {metrics['model_size_mb']:.2f} MB",
        f"- Training time: {metrics['training_seconds'] / 60:.1f} minutes",
        f"- AMP enabled: {metrics['amp_enabled']}", "", "## Per-class test results", "",
        "| Class | Precision | Recall | F1 | Support |", "|---|---:|---:|---:|---:|", *class_rows,
        "", "## Configuration", "", "```json", json.dumps(config_json, indent=2), "```", "",
        "## Artifacts", "",
        "- `efficientnet_b0_best.pt` — best checkpoint selected by validation accuracy.",
        "- `efficientnet_b0_training_history.csv` and `efficientnet_b0_training_curves.png` — training history.",
        "- `efficientnet_b0_test_metrics.json` and `efficientnet_b0_test_classification_report.csv` — held-out test metrics.",
        "- `efficientnet_b0_test_confusion_matrix.csv` and `efficientnet_b0_test_confusion_matrix.png` — held-out test confusion matrix.",
        "", "The test set was evaluated once after selecting the checkpoint using validation data.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def train_efficientnet_b0(config: EfficientNetB0Config | None = None) -> dict[str, Any]:
    """Train the classifier head, fine-tune the final feature block, and evaluate once."""
    cfg = config or EfficientNetB0Config()
    _set_seed(cfg.random_seed)
    ensure_dir(cfg.output_dir)
    config_data = {**asdict(cfg), "splits_dir": str(cfg.splits_dir), "output_dir": str(cfg.output_dir)}
    (cfg.output_dir / "efficientnet_b0_training_config.json").write_text(
        json.dumps(config_data, indent=2), encoding="utf-8"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is unavailable. Refusing to silently start CPU training.")
    torch.hub.set_dir(str(cfg.output_dir / ".torch_hub"))
    data = create_dataloaders(DataConfig(
        splits_dir=cfg.splits_dir,
        input_size=cfg.input_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=True,
        random_seed=cfg.random_seed,
    ))
    model = _build_model(data["num_classes"], cfg.pretrained).to(device)
    use_amp = bool(cfg.use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(weight=data["class_weights"].to(device))
    checkpoint_path = cfg.output_dir / "efficientnet_b0_best.pt"
    history: list[dict[str, Any]] = []
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    stale_epochs = 0
    global_epoch = 0
    started = time.perf_counter()

    for phase, epochs, lr in [
        ("head", cfg.head_epochs, cfg.head_learning_rate),
        ("finetune", cfg.finetune_epochs, cfg.finetune_learning_rate),
    ]:
        trainable = _set_phase(model, phase)
        optimizer = AdamW(trainable, lr=lr, weight_decay=cfg.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.3, patience=1)
        for phase_epoch in range(1, epochs + 1):
            global_epoch += 1
            epoch_started = time.perf_counter()
            train_loss, train_accuracy = _run_epoch(
                model, data["train_loader"], device, criterion, use_amp, optimizer, scaler, phase
            )
            val_loss, val_accuracy = _run_epoch(
                model, data["val_loader"], device, criterion, use_amp
            )
            scheduler.step(val_loss)
            record = {
                "epoch": global_epoch,
                "phase": phase,
                "phase_epoch": phase_epoch,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "epoch_seconds": time.perf_counter() - epoch_started,
                "gpu_max_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2,
            }
            history.append(record)
            print(
                f"[{phase} {phase_epoch}/{epochs}] epoch={global_epoch} "
                f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_accuracy:.4f} "
                f"lr={record['learning_rate']:.2g} time={record['epoch_seconds']:.1f}s",
                flush=True,
            )
            improved = val_accuracy > best_val_accuracy or (
                val_accuracy == best_val_accuracy and val_loss < best_val_loss
            )
            if improved:
                best_val_accuracy, best_val_loss, stale_epochs = val_accuracy, val_loss, 0
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "class_names": data["class_names"],
                    "label_map": data["label_map"],
                    "input_size": cfg.input_size,
                    "architecture": "efficientnet_b0",
                    "weights": "EfficientNet_B0_Weights.DEFAULT" if cfg.pretrained else None,
                    "config": {**asdict(cfg), "splits_dir": str(cfg.splits_dir), "output_dir": str(cfg.output_dir)},
                    "epoch": global_epoch,
                    "phase": phase,
                    "val_accuracy": val_accuracy,
                    "val_loss": val_loss,
                }, checkpoint_path)
            else:
                stale_epochs += 1
            if phase == "finetune" and stale_epochs >= cfg.patience:
                print(f"Early stopping after {stale_epochs} non-improving fine-tune epochs.", flush=True)
                break

    training_seconds = time.perf_counter() - started
    history_df = pd.DataFrame(history)
    history_df.to_csv(cfg.output_dir / "efficientnet_b0_training_history.csv", index=False)
    _save_curves(history_df, cfg.output_dir / "efficientnet_b0_training_curves.png")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, report_df, matrix_df = _evaluate_test(
        model, data["test_loader"], device, data["class_names"], use_amp
    )
    report_df.to_csv(cfg.output_dir / "efficientnet_b0_test_classification_report.csv")
    matrix_df.to_csv(cfg.output_dir / "efficientnet_b0_test_confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(11, 9), dpi=150)
    sns.heatmap(matrix_df, annot=False, cmap="Greens", fmt="d", ax=ax)
    ax.set(title="EfficientNetB0 Test Confusion Matrix", xlabel="Predicted class", ylabel="True class")
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "efficientnet_b0_test_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)
    test_metrics.update({
        "best_checkpoint_epoch": int(checkpoint["epoch"]),
        "best_checkpoint_phase": checkpoint["phase"],
        "best_validation_accuracy": float(checkpoint["val_accuracy"]),
        "best_validation_loss": float(checkpoint["val_loss"]),
        "training_seconds": float(training_seconds),
        "model_size_mb": checkpoint_path.stat().st_size / 1024**2,
        "device": torch.cuda.get_device_name(device),
        "cuda_version": torch.version.cuda,
        "amp_enabled": use_amp,
        "config": {**asdict(cfg), "splits_dir": str(cfg.splits_dir), "output_dir": str(cfg.output_dir)},
    })
    (cfg.output_dir / "efficientnet_b0_test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    _write_report(test_metrics, cfg, cfg.output_dir / "efficientnet_b0_report.md")
    (cfg.output_dir / "efficientnet_b0_model_metadata.json").write_text(
        json.dumps({
            "architecture": "efficientnet_b0",
            "class_names": checkpoint["class_names"],
            "label_map": checkpoint["label_map"],
            "input_size": checkpoint["input_size"],
            "weights": checkpoint["weights"],
            "best_checkpoint_epoch": checkpoint["epoch"],
            "best_checkpoint_phase": checkpoint["phase"],
            "best_validation_accuracy": checkpoint["val_accuracy"],
            "best_validation_loss": checkpoint["val_loss"],
        }, indent=2), encoding="utf-8"
    )
    return test_metrics


if __name__ == "__main__":
    result = train_efficientnet_b0()
    print(
        f"EfficientNetB0 complete: test accuracy={result['accuracy']:.4f}, "
        f"macro F1={result['macro_f1']:.4f}, checkpoint="
        f"{MODELS_DIR / 'classification' / 'efficientnet_b0_best.pt'}"
    )
