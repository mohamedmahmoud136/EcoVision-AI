"""Train and evaluate a pretrained ResNet50 on the prepared waste splits."""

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
from torchvision.models import ResNet50_Weights, resnet50

from src.classification.datasets import DataConfig, create_dataloaders
from src.utils.config import MODELS_DIR, RANDOM_SEED, SPLITS_DIR, ensure_dir


@dataclass
class ResNet50Config:
    """Reproducible training configuration for the Phase 6 ResNet50 run."""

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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_model(num_classes: int, pretrained: bool) -> nn.Module:
    weights = ResNet50_Weights.DEFAULT if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _set_phase(model: nn.Module, phase: str) -> list[nn.Parameter]:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True
    if phase == "finetune":
        for parameter in model.layer4.parameters():
            parameter.requires_grad = True
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _train_epoch(
    model: nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    phase: str,
    use_amp: bool,
) -> tuple[float, float]:
    model.train()
    # Keep frozen BatchNorm running statistics fixed during transfer learning.
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and (
            phase == "head" or not any(p.requires_grad for p in module.parameters())
        ):
            module.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


@torch.inference_mode()
def _validate(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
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
        start = time.perf_counter()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_seconds += time.perf_counter() - start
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
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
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
    report_df = pd.DataFrame(report).T
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    return metrics, report_df, cm_df


def _save_curves(history: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=140)
    axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="Train")
    axes[0].plot(history["epoch"], history["val_loss"], marker="o", label="Validation")
    axes[0].set(title="ResNet50 Loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_accuracy"], marker="o", label="Train")
    axes[1].plot(history["epoch"], history["val_accuracy"], marker="o", label="Validation")
    axes[1].set(title="ResNet50 Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def train_resnet50(config: ResNet50Config | None = None) -> dict[str, Any]:
    """Train in two stages, select by validation accuracy, and evaluate test once."""
    cfg = config or ResNet50Config()
    _set_seed(cfg.random_seed)
    ensure_dir(cfg.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is unavailable. Refusing to silently start CPU training.")

    # Keep torchvision's pretrained-weight cache inside the workspace so the
    # run does not depend on write access to the user's profile directory.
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
    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(weight=data["class_weights"].to(device))
    history: list[dict[str, Any]] = []
    checkpoint_path = cfg.output_dir / "resnet50_best.pt"
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    stale_epochs = 0
    global_epoch = 0
    training_started = time.perf_counter()

    phase_specs = [
        ("head", cfg.head_epochs, cfg.head_learning_rate),
        ("finetune", cfg.finetune_epochs, cfg.finetune_learning_rate),
    ]
    for phase, epochs, learning_rate in phase_specs:
        trainable = _set_phase(model, phase)
        optimizer = AdamW(trainable, lr=learning_rate, weight_decay=cfg.weight_decay)
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.3, patience=1)
        for phase_epoch in range(1, epochs + 1):
            global_epoch += 1
            epoch_started = time.perf_counter()
            train_loss, train_acc = _train_epoch(
                model, data["train_loader"], optimizer, criterion, scaler, device, phase, use_amp
            )
            val_loss, val_acc = _validate(model, data["val_loader"], criterion, device, use_amp)
            scheduler.step(val_loss)
            row = {
                "epoch": global_epoch,
                "phase": phase,
                "phase_epoch": phase_epoch,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "epoch_seconds": time.perf_counter() - epoch_started,
                "gpu_max_memory_mb": (
                    torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0.0
                ),
            }
            history.append(row)
            print(
                f"[{phase} {phase_epoch}/{epochs}] epoch={global_epoch} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                f"lr={row['learning_rate']:.2g} time={row['epoch_seconds']:.1f}s",
                flush=True,
            )
            improved = val_acc > best_val_accuracy or (
                val_acc == best_val_accuracy and val_loss < best_val_loss
            )
            if improved:
                best_val_accuracy = val_acc
                best_val_loss = val_loss
                stale_epochs = 0
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "class_names": data["class_names"],
                    "label_map": data["label_map"],
                    "input_size": cfg.input_size,
                    "architecture": "resnet50",
                    "weights": "ResNet50_Weights.DEFAULT" if cfg.pretrained else None,
                    "config": {**asdict(cfg), "splits_dir": str(cfg.splits_dir), "output_dir": str(cfg.output_dir)},
                    "epoch": global_epoch,
                    "phase": phase,
                    "val_accuracy": val_acc,
                    "val_loss": val_loss,
                }, checkpoint_path)
            else:
                stale_epochs += 1
            if phase == "finetune" and stale_epochs >= cfg.patience:
                print(f"Early stopping after {stale_epochs} non-improving fine-tune epochs.", flush=True)
                break

    total_training_seconds = time.perf_counter() - training_started
    history_df = pd.DataFrame(history)
    history_df.to_csv(cfg.output_dir / "resnet50_training_history.csv", index=False)
    _save_curves(history_df, cfg.output_dir / "resnet50_training_curves.png")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, report_df, cm_df = _evaluate_test(
        model, data["test_loader"], device, data["class_names"], use_amp
    )
    report_df.to_csv(cfg.output_dir / "resnet50_test_classification_report.csv")
    cm_df.to_csv(cfg.output_dir / "resnet50_test_confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(11, 9), dpi=150)
    sns.heatmap(cm_df, annot=False, cmap="Blues", fmt="d", ax=ax)
    ax.set(title="ResNet50 Test Confusion Matrix", xlabel="Predicted class", ylabel="True class")
    fig.tight_layout()
    fig.savefig(cfg.output_dir / "resnet50_test_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)

    test_metrics.update({
        "best_checkpoint_epoch": int(checkpoint["epoch"]),
        "best_checkpoint_phase": checkpoint["phase"],
        "best_validation_accuracy": float(checkpoint["val_accuracy"]),
        "best_validation_loss": float(checkpoint["val_loss"]),
        "training_seconds": float(total_training_seconds),
        "model_size_mb": checkpoint_path.stat().st_size / 1024**2,
        "device": torch.cuda.get_device_name(device),
        "cuda_version": torch.version.cuda,
        "amp_enabled": use_amp,
        "config": {**asdict(cfg), "splits_dir": str(cfg.splits_dir), "output_dir": str(cfg.output_dir)},
    })
    (cfg.output_dir / "resnet50_test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    _write_report(test_metrics, cfg, cfg.output_dir / "resnet50_report.md")
    return test_metrics


def _write_report(metrics: dict[str, Any], cfg: ResNet50Config, path: Path) -> None:
    report = metrics["classification_report"]
    class_rows = [
        f"| {name} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1-score']:.4f} | {int(row['support'])} |"
        for name, row in report.items()
        if name not in {"accuracy", "macro avg", "weighted avg"} and isinstance(row, dict)
    ]
    content = [
        "# ResNet50 Classification Results",
        "",
        "## Run summary",
        "",
        f"- Device: {metrics['device']} (CUDA {metrics['cuda_version']})",
        f"- Best validation accuracy: {metrics['best_validation_accuracy']:.4f} (epoch {metrics['best_checkpoint_epoch']}, {metrics['best_checkpoint_phase']})",
        f"- Test accuracy: {metrics['accuracy']:.4f}",
        f"- Test macro precision / recall / F1: {metrics['macro_precision']:.4f} / {metrics['macro_recall']:.4f} / {metrics['macro_f1']:.4f}",
        f"- Test weighted F1: {metrics['weighted_f1']:.4f}",
        f"- Model forward latency: {metrics['model_forward_ms_per_image']:.3f} ms/image",
        f"- Checkpoint size: {metrics['model_size_mb']:.2f} MB",
        f"- Training time: {metrics['training_seconds'] / 60:.1f} minutes",
        f"- AMP enabled: {metrics['amp_enabled']}",
        "",
        "## Per-class test results",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
        *class_rows,
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps({**asdict(cfg), "splits_dir": str(cfg.splits_dir), "output_dir": str(cfg.output_dir)}, indent=2),
        "```",
        "",
        "## Artifacts",
        "",
        "- `resnet50_best.pt` — best checkpoint selected by validation accuracy.",
        "- `resnet50_training_history.csv` and `resnet50_training_curves.png` — training and validation history.",
        "- `resnet50_test_metrics.json` and `resnet50_test_classification_report.csv` — held-out test metrics.",
        "- `resnet50_test_confusion_matrix.csv` and `resnet50_test_confusion_matrix.png` — held-out test confusion matrix.",
        "",
        "The test set was evaluated once after selecting the checkpoint using validation data.",
        "",
    ]
    path.write_text("\n".join(content), encoding="utf-8")


if __name__ == "__main__":
    result = train_resnet50()
    print(
        f"ResNet50 complete: test accuracy={result['accuracy']:.4f}, "
        f"macro F1={result['macro_f1']:.4f}, checkpoint={MODELS_DIR / 'classification' / 'resnet50_best.pt'}"
    )
