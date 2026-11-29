# TACO YOLO11 Training & Evaluation Report

## Environment

- **PyTorch**: `2.11.0+cu128`
- **GPU**: `NVIDIA GeForce RTX 4060 Laptop GPU` (`8.0 GB` VRAM)

## Model Comparison (Held-Out Test Set)

| Model | Val mAP50 | Val mAP50-95 | Test mAP50 | Test mAP50-95 | Precision | Recall | Inference (ms/img) | Size (MB) | Params | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| yolo11n | 0.1810 | 0.1461 | 0.2225 | 0.1891 | 0.5054 | 0.2061 | 5.71 | 5.25 | 2,619,220 | 3697.7 |
| yolo11s | 0.1981 | 0.1642 | 0.2445 | 0.2049 | 0.6549 | 0.1908 | 7.17 | 18.31 | 9,451,012 | 3956.8 |

## Selection

- **Selected model**: `yolo11s` (highest held-out test mAP50-95: `0.2049`).
- See `<model>_per_class_test_metrics.csv` for per-class AP and zero-support / prediction-only class breakdowns.
