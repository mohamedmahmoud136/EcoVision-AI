"""Checkpoint-based single and batch image classification inference."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import efficientnet_b0, resnet50

from src.classification.datasets import get_transforms
from src.utils.config import CLASSIFICATION_RAW_DIR, SPLITS_DIR, ensure_dir


class WasteClassifier:
    """Load one saved classifier and predict one or many image paths."""

    def __init__(self, checkpoint_path: Path, device: str = "auto") -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {self.checkpoint_path}")
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto"
            else device
        )
        # Checkpoints are produced by this project and include model metadata.
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.architecture = checkpoint.get("architecture", "resnet50")
        self.class_names = list(checkpoint["class_names"])
        self.label_map = dict(checkpoint["label_map"])
        self.input_size = int(checkpoint.get("input_size", 224))
        if self.architecture == "resnet50":
            model = resnet50(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(self.class_names))
        elif self.architecture == "efficientnet_b0":
            model = efficientnet_b0(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(self.class_names))
        else:
            raise ValueError(f"Unsupported checkpoint architecture: {self.architecture}")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model = model.to(self.device).eval()
        self.transform = get_transforms("test", self.input_size)

    def predict_one(self, image_path: str | Path, top_k: int = 3) -> dict[str, Any]:
        """Predict one image; invalid inputs return an error record."""
        return self.predict_many([image_path], top_k=top_k)[0]

    @torch.inference_mode()
    def predict_many(
        self,
        image_paths: Iterable[str | Path],
        top_k: int = 3,
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        """Predict multiple images, preserving order and isolating invalid files."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        paths = [Path(path) for path in image_paths]
        results: list[dict[str, Any] | None] = [None] * len(paths)

        for start in range(0, len(paths), batch_size):
            end = min(start + batch_size, len(paths))
            tensors: list[torch.Tensor] = []
            indexes: list[int] = []
            for index in range(start, end):
                path = paths[index]
                try:
                    with Image.open(path) as source:
                        image = ImageOps.exif_transpose(source).convert("RGB")
                    tensors.append(self.transform(image))
                    indexes.append(index)
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    results[index] = {
                        "image_path": str(path),
                        "status": "error",
                        "error": f"Could not load image: {exc}",
                    }

            if not tensors:
                continue
            images = torch.stack(tensors).to(self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            inference_start = time.perf_counter()
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=self.device.type == "cuda",
            ):
                logits = self.model(images)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            ms_per_image = (time.perf_counter() - inference_start) * 1000 / len(indexes)
            probabilities = torch.softmax(logits, dim=1)
            values, indices = probabilities.topk(min(top_k, len(self.class_names)), dim=1)
            probability_rows = probabilities.cpu().tolist()
            for row, index in enumerate(indexes):
                top_predictions = [
                    {"class_name": self.class_names[int(class_idx)], "confidence": float(score)}
                    for score, class_idx in zip(values[row].cpu(), indices[row].cpu())
                ]
                best = top_predictions[0]
                results[index] = {
                    "image_path": str(paths[index]),
                    "status": "ok",
                    "predicted_class": best["class_name"],
                    "confidence": best["confidence"],
                    "top_k": top_predictions,
                    "probability_distribution": {
                        class_name: float(score)
                        for class_name, score in zip(self.class_names, probability_rows[row])
                    },
                    "inference_ms_per_image": ms_per_image,
                }
        return [item for item in results if item is not None]


def run_test_set_demo(
    checkpoint_path: Path,
    output_dir: Path,
    manifest_path: Path = SPLITS_DIR / "test.csv",
    dataset_dir: Path = CLASSIFICATION_RAW_DIR,
    examples_per_status: int = 12,
    batch_size: int = 32,
    seed: int = 42,
    device: str = "auto",
) -> dict[str, Any]:
    """Run predictions on the held-out test set and save a visual demo."""
    manifest = pd.read_csv(manifest_path)
    classifier = WasteClassifier(checkpoint_path, device=device)
    image_paths = [dataset_dir / path for path in manifest["relative_path"].tolist()]
    predictions = classifier.predict_many(image_paths, top_k=3, batch_size=batch_size)
    rows: list[dict[str, Any]] = []
    for row, prediction in zip(manifest.itertuples(index=False), predictions):
        top3 = prediction.get("top_k", [])
        rows.append({
            "relative_path": row.relative_path,
            "true_class": row.class_name,
            "predicted_class": prediction.get("predicted_class"),
            "confidence": prediction.get("confidence"),
            "top3": json.dumps(top3, ensure_ascii=False),
            "top3_correct": row.class_name in [item["class_name"] for item in top3],
            "correct": row.class_name == prediction.get("predicted_class"),
            "status": prediction["status"],
            "error": prediction.get("error", ""),
        })
    results_df = pd.DataFrame(rows)
    ensure_dir(output_dir)
    results_df.to_csv(output_dir / "resnet50_test_predictions.csv", index=False)

    valid = results_df[results_df["status"] == "ok"]
    summary = {
        "checkpoint": str(checkpoint_path),
        "architecture": classifier.architecture,
        "device": str(classifier.device),
        "test_images_requested": int(len(results_df)),
        "valid_images": int(len(valid)),
        "invalid_images": int((results_df["status"] != "ok").sum()),
        "top1_accuracy": float(valid["correct"].mean()) if len(valid) else 0.0,
        "top3_accuracy": float(valid["top3_correct"].mean()) if len(valid) else 0.0,
        "mean_confidence": float(valid["confidence"].mean()) if len(valid) else 0.0,
        "examples_per_status": examples_per_status,
    }
    (output_dir / "resnet50_inference_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    correct_df = valid[valid["correct"]].sample(
        n=min(examples_per_status, int(valid["correct"].sum())), random_state=seed
    )
    incorrect_df = valid[~valid["correct"]].sample(
        n=min(examples_per_status, int((~valid["correct"]).sum())), random_state=seed
    )
    selected = pd.concat([correct_df, incorrect_df], ignore_index=True)
    examples_dir = ensure_dir(output_dir / "examples")
    selected_rows: list[dict[str, Any]] = []
    for index, example in enumerate(selected.itertuples(index=False)):
        original = dataset_dir / example.relative_path
        status = "correct" if example.correct else "incorrect"
        filename = f"{index + 1:02d}_{status}_{example.true_class}_as_{example.predicted_class}_{original.name}"
        destination = examples_dir / filename
        if not destination.exists():
            shutil.copy2(original, destination)
        selected_rows.append({
            "image_file": filename,
            "relative_path": example.relative_path,
            "true_class": example.true_class,
            "predicted_class": example.predicted_class,
            "confidence": float(example.confidence),
            "top3": example.top3,
            "correct": bool(example.correct),
        })
    pd.DataFrame(selected_rows).to_csv(output_dir / "resnet50_prediction_examples.csv", index=False)
    _save_prediction_grid(selected_rows, examples_dir, output_dir / "resnet50_prediction_examples.png")
    return summary


def _save_prediction_grid(rows: list[dict[str, Any]], images_dir: Path, output_path: Path) -> None:
    if not rows:
        return
    columns = 4
    rows_count = (len(rows) + columns - 1) // columns
    fig, axes = plt.subplots(rows_count, columns, figsize=(14, rows_count * 3.4), dpi=130)
    axes_array = pd.Series(axes.ravel() if hasattr(axes, "ravel") else [axes]).tolist()
    for ax, row in zip(axes_array, rows):
        with Image.open(images_dir / row["image_file"]) as source:
            ax.imshow(source.convert("RGB"))
        status = "CORRECT" if row["correct"] else "INCORRECT"
        ax.set_title(
            f"{status}\nTrue: {row['true_class']} | Pred: {row['predicted_class']}\n"
            f"Confidence: {row['confidence']:.1%}",
            fontsize=8,
            color="darkgreen" if row["correct"] else "darkred",
        )
        ax.axis("off")
    for ax in axes_array[len(rows):]:
        ax.axis("off")
    fig.suptitle("ResNet50 Predictions on Held-Out Test Images", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, nargs="*", help="Predict one or more images")
    parser.add_argument("--test-manifest", type=Path, help="Run the held-out test-set demo")
    parser.add_argument("--dataset-dir", type=Path, default=CLASSIFICATION_RAW_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="auto", help="auto, cpu, or a torch device string")
    parser.add_argument("--examples-per-status", type=int, default=12)
    args = parser.parse_args()
    if args.test_manifest:
        if args.output_dir is None:
            parser.error("--output-dir is required with --test-manifest")
        result = run_test_set_demo(
            args.checkpoint,
            args.output_dir,
            manifest_path=args.test_manifest,
            dataset_dir=args.dataset_dir,
            examples_per_status=args.examples_per_status,
            device=args.device,
        )
        print(json.dumps(result, indent=2))
    elif args.image:
        classifier = WasteClassifier(args.checkpoint, device=args.device)
        print(json.dumps(classifier.predict_many(args.image, top_k=3), indent=2))
    else:
        parser.error("Provide --image (one or many paths) or --test-manifest")


if __name__ == "__main__":
    main()
