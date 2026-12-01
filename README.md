# EcoVision AI

**Intelligent Computer Vision & Object Detection Platform**<br>
*See Beyond Objects. Understand the World.*

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-00FFFF?logo=yolo&logoColor=black)](https://docs.ultralytics.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.61.1-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Tests](https://img.shields.io/badge/pytest-44%20passed-2EA44F)](tests/)

EcoVision AI is an intelligent computer vision platform combining waste classification, specialized waste detection, and general object detection through deep learning. It brings together 12-category image classification (ResNet50 and EfficientNetB0), custom-trained TACO waste detection (YOLO11n and YOLO11s), and general object detection with official COCO-pretrained YOLO11s weights. The dark-themed Streamlit application supports single images, batch classification, and video analysis.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [Models and Architecture](#models-and-architecture)
4. [Model Performance](#model-performance)
5. [Technology Stack](#technology-stack)
6. [Visual Results and Evaluation Artifacts](#visual-results-and-evaluation-artifacts)
7. [Installation and Local Setup](#installation-and-local-setup)
8. [Model Checkpoint Setup](#model-checkpoint-setup)
9. [Deployment](#deployment)
10. [Repository Structure](#repository-structure)
11. [Evaluation and Testing](#evaluation-and-testing)
12. [Limitations and Future Scope](#limitations-and-future-scope)
13. [License and Acknowledgments](#license-and-acknowledgments)

---

## Project Overview

Manual waste sorting is slow, inconsistent, and difficult to scale across diverse recycling streams and outdoor litter environments. EcoVision AI combines environmental analysis with broader computer vision capabilities:

- **Whole-Image Waste Classification:** Given a single isolated waste item, classify it into one of **12 material/item categories** using fine-tuned convolutional backbones (**ResNet50** and **EfficientNetB0**).
- **Waste Object Detection:** Choose custom-trained **Waste Detection (TACO)** with YOLO11s/YOLO11n across 60 litter categories.
- **General Object Detection:** Use official **YOLO11s pretrained on COCO** to recognize 80 general object categories. This model is not custom-trained by this project; COCO and TACO class IDs and names remain separate.

Image classification, detection, and video analysis share a unified Streamlit interface with cached model loading (`@st.cache_resource`), EXIF orientation normalization, H.264 browser-compatible video export, and SQLite-backed runtime telemetry.

---

## Key Features

The EcoVision AI application (`app/main.py`) provides six horizontal navigation workspaces:

| Workspace | Module | Capabilities |
|---|---|---|
| **Overview** | `app/pages/dashboard.py` | Model readiness summary (ResNet50, EfficientNetB0, custom TACO YOLO11s/YOLO11n), CUDA/CPU status, held-out test metric preview, and workflow cards. |
| **Image Classification** | `app/pages/image_classification.py` | Single-image upload (`JPG`, `JPEG`, `PNG`, `BMP`, `WEBP`, `TIF`, `TIFF`), top-1 prediction, top-3 probability breakdown, and optional side-by-side ResNet50 vs. EfficientNetB0 comparison. |
| **Batch Classification** | `app/pages/batch_classification.py` | Multi-image classification with per-image predictions, confidence scores, and downloadable CSV summary report. |
| **Object Detection** | `app/pages/object_detection.py` | Select **Waste Detection (TACO)** or **General Object Detection (COCO)**, with model-specific class names, confidence threshold, annotated bounding-box image, per-class object counts, and detections table. |
| **Video Analysis** | `app/pages/video_classification.py` | Unified video pipeline supporting TACO/COCO **Object Detection** with sampled-frame or ByteTrack modes and **Frame Classification (ResNet50 / EfficientNetB0)** on `MP4`, `AVI`, `MOV`, and `MKV` uploads. Preserves original video FPS, frame count, and duration, muxes audio when available, and exports browser-playable H.264 MP4 + CSV reports. |
| **Model Intelligence** | `app/pages/model_comparison.py` | Classification and custom TACO detection held-out benchmarks, separate 12-class and 60-category metric views, training/diagnostic charts, the pretrained COCO model profile, and SQLite runtime analytics. |

---

## Models and Architecture

EcoVision AI keeps classification, TACO detection, and COCO detection in distinct label spaces rather than forcing an unverified mapping between them:

| Task | Model | Architecture / Role | Dataset & Label Space | Checkpoint |
|---|---|---|---|---|
| **Classification** | **ResNet50** | High-accuracy 12-class classifier (default classification model) | Garbage Classification (12 classes, 15,515 raw images; 2,351 held-out test images) | `models/classification/resnet50_best.pt` |
| **Classification** | **EfficientNetB0** | Lightweight 12-class classifier for fast CPU/GPU inference | Garbage Classification (12 classes) | `models/classification/efficientnet_b0_best.pt` |
| **Object Detection** | **YOLO11s** | Primary 60-class detector (default detection model, 9.45M params) | TACO Cleaned & YOLO11-prepared (60 categories; 1,500 images: 1,050 train / 300 val / 150 test) | `models/detection/yolo11s/weights/best.pt` |
| **Object Detection** | **YOLO11n** | Lightweight 60-class nano detector (2.62M params) | TACO Cleaned & YOLO11-prepared (60 categories) | `models/detection/yolo11n/weights/best.pt` |
| **Object Detection** | **YOLO11s COCO** | General-purpose 80-class pretrained detector | COCO (80 categories; class names supplied by the official pretrained weights) | `yolo11s.pt` (downloaded by Ultralytics on first COCO selection; ignored by Git) |

### Label Spaces

- **Garbage Classification (12 classes):** `battery`, `biological`, `brown-glass`, `cardboard`, `clothes`, `green-glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`, `white-glass`.
- **TACO Detection (60 categories):** Fine-grained litter taxonomy including `Aluminium foil`, `Bottle cap`, `Broken glass`, `Cigarette`, `Clear plastic bottle`, `Drink can`, `Food waste`, `Glass bottle`, `Paper bag`, `Plastic bag & wrapper`, `Styrofoam piece`, `Unlabeled litter`, and 48 additional categories defined in `models/detection/yolo11s/args.yaml` / `results/detection/training/`.
- **COCO Detection (80 categories):** General objects such as `person`, `bicycle`, `car`, and `traffic light`. The selected model supplies its own names and IDs; COCO IDs are never mapped to TACO IDs.

---

## Model Performance

All metrics below are **verified held-out test-set results** loaded directly from saved evaluation artifacts. Classification metrics (single-label accuracy/F1 over 2,351 test images) and object detection metrics (COCO/YOLO IoU-based mAP, precision, and recall over 150 TACO test images) are reported separately.

### Classification (Held-Out Test Set — 2,351 Images, 12 Classes)

| Model | Test Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall | Model Size | Forward Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ResNet50** | **97.8307%** | **97.2683%** | **97.8338%** | 97.1743% | 97.3974% | 90.08 MB | 1.09 ms/img |
| **EfficientNetB0** | 96.8949% | 95.8045% | 96.8873% | 95.6401% | 96.0426% | 15.64 MB | 0.79 ms/img |

Source: `models/classification/resnet50_test_metrics.json`, `models/classification/efficientnet_b0_test_metrics.json`.

### Object Detection (Held-Out Test Set — 150 TACO Images, 60 Categories)

| Model | Test mAP50 | Test mAP50-95 | Precision | Recall | Inference Time | Epochs | Model Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| **YOLO11s** (Selected Default) | **0.2445** | **0.2049** | **0.6549** | 0.1908 | 7.17 ms/img | 100 | 18.31 MB |
| **YOLO11n** | 0.2225 | 0.1891 | 0.5054 | **0.2061** | 5.71 ms/img | 67 (early stop) | 5.25 MB |

Source: `results/detection/training/model_comparison.json`, `results/detection/training/training_summary.json`.

---

## Technology Stack

- **Language:** Python 3.14
- **Deep Learning:** PyTorch `2.11.0+cu128`, Torchvision `0.26.0+cu128`, Ultralytics `8.4.221`
- **Computer Vision & Video:** OpenCV (`opencv-python-headless 5.0.0.93`), Pillow `12.3.0`, `imageio-ffmpeg 0.8.2` (H.264 `libx264` / `yuv420p` transcoding)
- **Web Interface:** Streamlit `1.61.1`
- **Data & Visualization:** NumPy `2.5.1`, Pandas `3.0.5`, Matplotlib `3.11.1`, Seaborn `0.13.2`, scikit-learn `1.9.0`
- **Testing & Storage:** `pytest 9.1.1`, SQLite (local runtime analytics)

---

## Visual Results and Evaluation Artifacts

Representative evaluation plots and test predictions included in this repository:

### Classification Model Comparison & Confusion Matrix
![Classification Model Metrics Comparison](results/classification/comparison/model_metrics_comparison.png)
![ResNet50 Test Confusion Matrix](models/classification/resnet50_test_confusion_matrix.png)

### Object Detection Test Predictions & Precision-Recall Curve (YOLO11s)
![YOLO11s Test Prediction Sample](models/detection/yolo11s_test_predictions/000004.jpg)
![YOLO11s Precision-Recall Curve](models/detection/yolo11s_test_eval/BoxPR_curve.png)

> Note: Interactive Streamlit UI screenshots for Overview and Video Analysis are not stored as static images in this repository; launch the app locally to inspect the live dark-themed interface.

---

## Installation and Local Setup

Datasets are **not required** for inference or running the Streamlit application.

### 1. Clone the Repository
```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Smart-Waste-AI
```

### 2. Create and Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
> Note: `requirements.txt` includes `--extra-index-url https://download.pytorch.org/whl/cu128` for CUDA 12.8 on Windows/Linux. If you are on a CPU-only machine or macOS, install standard CPU `torch` and `torchvision` wheels if needed.

### 4. Verify Model Checkpoints
Ensure the trained `.pt` checkpoints are present under `models/` (see [Model Checkpoint Setup](#model-checkpoint-setup)).

### 5. Run the Streamlit Application
```bash
python -m streamlit run app/main.py
```
Open the local URL printed by Streamlit (by default `http://localhost:8501`).

---

## Model Checkpoint Setup

The application expects the following trained checkpoints (configured in `app/config.py`):

```text
models/
├── classification/
│   ├── resnet50_best.pt              # 90.08 MB (default classifier)
│   └── efficientnet_b0_best.pt       # 15.64 MB
└── detection/
    ├── yolo11s/
    │   └── weights/
    │       └── best.pt               # 18.31 MB (default detector)
    └── yolo11n/
        └── weights/
            └── best.pt               #  5.25 MB
```

The COCO-pretrained `yolo11s.pt` file is not required in the repository. When **General Object Detection (COCO)** is selected, Ultralytics loads `YOLO("yolo11s.pt")` and downloads the official weights automatically if they are not already available locally. No COCO download occurs during application startup or while using the TACO mode. The weight filename is excluded by `.gitignore`.

- **Included in Repository:** All four trained `best.pt` checkpoints listed above are under GitHub's 100 MB file size limit and are tracked in the repository so the application works immediately after cloning.
- **Missing Checkpoint Handling:** `ModelManager` (`app/core/model_manager.py`) and `DetectionModelManager` (`app/core/detection_model_manager.py`) discover checkpoints lazily. If a checkpoint is missing, the Overview status pill reports `Missing`, the missing model is omitted from selectable model dropdowns, and `FileNotFoundError` is raised cleanly on direct load attempts without crashing unrelated pages.

---

## Deployment

> **Status:** This application is currently verified for **local execution**. It has not yet been deployed to a public cloud host.

### Deployment Guide (Streamlit Community Cloud / Container)
1. Ensure all 4 trained checkpoints under `models/` and `requirements.txt` are present in the pushed `main` branch.
2. For **Streamlit Community Cloud**:
   - Connect the GitHub repository, set branch to `main`, and set the main file path to `app/main.py`.
   - Note that Streamlit Community Cloud runs on CPU; `WasteClassifier` and `WasteDetector` automatically fall back to CPU when `torch.cuda.is_available()` is `False`.
3. For **Docker / Cloud VM**:
   - Install `requirements.txt` (using CPU or matching CUDA PyTorch wheels) and run:
     ```bash
     python -m streamlit run app/main.py --server.port 8501 --server.address 0.0.0.0
     ```

---

## Repository Structure

```text
Smart-Waste-AI/
├── app/
│   ├── config.py
│   ├── main.py
│   ├── core/
│   │   ├── detection_model_manager.py
│   │   ├── model_manager.py
│   │   └── service_registry.py
│   ├── pages/
│   │   ├── analytics.py
│   │   ├── batch_classification.py
│   │   ├── dashboard.py
│   │   ├── image_classification.py
│   │   ├── model_comparison.py
│   │   ├── object_detection.py
│   │   └── video_classification.py
│   ├── services/
│   │   ├── analytics_service.py
│   │   ├── batch_service.py
│   │   ├── classification_service.py
│   │   ├── detection_service.py
│   │   ├── model_comparison_service.py
│   │   └── video_service.py
│   └── ui/
│       ├── components.py
│       └── theme.py
├── models/
│   ├── classification/               # resnet50_best.pt, efficientnet_b0_best.pt, metrics & plots
│   └── detection/                    # yolo11s/weights/best.pt, yolo11n/weights/best.pt, eval curves
├── notebooks/                        # EDA, audit, and training notebooks
├── results/
│   ├── classification/               # Audit, EDA, splits, comparison tables & plots
│   └── detection/                    # TACO audit, cleaning review, YOLO prep, training summaries
├── src/
│   ├── classification/               # Dataset audit, EDA, preprocessing, training, image & video inference
│   ├── detection/                    # COCO audit, cleaning, COCO-to-YOLO, YOLO11 training & inference
│   └── utils/                        # Shared paths/config and H.264 video encoding helpers
├── tests/                            # Automated pytest suite (44 tests)
├── CLASSIFICATION_FINAL_AUDIT.md
├── PROGRESS.md
├── README.md
└── requirements.txt
```

*(Local-only directories such as `datasets/`, `.venv/`, `__pycache__/`, `.pytest_cache/`, base pretrained weights, and `results/application_analytics.sqlite3*` are excluded via `.gitignore`.)*

---

## Evaluation and Testing

Run the full automated test suite with:

```bash
python -m pytest -v
```

### Verified Test Coverage
- **Classification & Preprocessing (`test_dataset_audit.py`, `test_classification_eda.py`, `test_preprocessing.py`, `test_inference.py`):** Dataset audit checks, duplicate detection, deterministic validation/test transforms, top-3 batch inference, invalid/unsupported file handling.
- **Detection Data Pipeline & Training (`test_detection_dataset_audit.py`, `test_detection_dataset_cleaning.py`, `test_coco_to_yolo.py`, `test_yolo_training.py`):** COCO audit, EXIF orientation repair, bounding-box clipping, source immutability, non-consecutive category ID mapping, YOLO11 config validation, and per-class evaluation helpers.
- **Video Pipelines (`test_video_inference.py`, `test_detection_integration.py`):** Sampled-frame classification and YOLO11 detection, full original-FPS / frame-count preservation, H.264 MP4 encoding (`ftyp` header & non-zero duration), and `video_processing_summary.json` generation.
- **App Services & Streamlit UI (`test_app_services.py`, `test_detection_integration.py`, `test_coco_detection.py`):** Lazy model loading/caching, automatic COCO weight loading and failure handling, TACO/COCO class isolation, image/video inference, CPU-mode Streamlit startup, model switching, and `AppTest` verification.

---

## Limitations and Future Scope

- **TACO Detection mAP:** TACO is a challenging, long-tailed 60-class litter dataset (`1,500` images total, with `14` rare/zero-support categories absent from the `150`-image test split). While YOLO11s achieves `0.6549` precision on test detections, overall `mAP50` is `0.2445` (`mAP50-95`: `0.2049`), so low-confidence or rare-class objects can be missed.
- **Video Annotation Continuity:** Between sampled inference intervals, non-sampled frames preserve the original video frame without bounding boxes rather than interpolating unverified boxes. Adding lightweight multi-object tracking (e.g., ByteTrack/BoT-SORT) is a natural next step.
- **External Domain Generalization:** Classification models were trained on curated studio/TrashNet-style images; real-world cluttered backgrounds are better handled by the YOLO11 object detector.

---

## License and Acknowledgments

- **License:** No repository license file has been added yet; all project source code is provided as part of the EcoVision AI project.
- **Datasets:**
  - **Garbage Classification Dataset** (12 waste classes) — third-party dataset used strictly for model training and evaluation.
  - **TACO (Trash Annotations in Context)** — third-party open litter object detection dataset (60 categories).
- **Pretrained Models & Frameworks:**
  - **PyTorch / Torchvision** pretrained **ResNet50** and **EfficientNetB0** weights.
  - **Ultralytics YOLO11** (`yolo11n`, `yolo11s`) pretrained checkpoints and training/inference framework.
