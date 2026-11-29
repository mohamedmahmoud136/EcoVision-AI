# Smart Waste Detection & Classification System — Project Progress Log

## Hardware & Environment Snapshot
- **OS**: Windows
- **GPU**: NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM), Driver `581.86`, CUDA `13.0` (via `nvidia-smi`)
- **System RAM**: 16 GB
- **Current Python Environment**: Python `3.14.3` (`C:\Users\user\AppData\Local\Python\pythoncore-3.14-64\python.exe`)
  - Classification stack: `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `numpy 2.5.1`, `pandas 3.0.5`, `matplotlib 3.11.1`, `seaborn 0.13.2`, `pillow 12.3.0`, `opencv-python-headless 5.0.0.93`, `scikit-learn 1.9.0`, `jupyter 1.1.1`, `streamlit 1.61.1`, `pytest 9.1.1`.
  - CUDA runtime available to PyTorch: `12.8`; GPU verified as `NVIDIA GeForce RTX 4060 Laptop GPU`.
  - `albumentations 2.0.8` is installed; `ultralytics` remains uninstalled and is outside the current classification phase.

## Stage Status
- **Stage 1 — Image Classification**: Both ResNet50 and EfficientNetB0 trained and evaluated. See `CLASSIFICATION_FINAL_AUDIT.md`.
- **Stage 2 — Object Detection (TACO)**: Not Started / Blocked until TACO dataset is downloaded and explicitly authorized
- **Stage 3 — Integration & Streamlit App**: Not Started

---

## Phase 1: Classification Dataset Audit — Completed (2026-11-28)
- **Dataset Located**: `datasets/classification/Garbage Classification/garbage_classification`
- **Original Dataset Modified**: No (strictly read-only inspection)
- **Key Verified Metrics**:
  - Total files scanned: `15,515` across `12` classes (`battery`, `biological`, `brown-glass`, `cardboard`, `clothes`, `green-glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`, `white-glass`).
  - Nested dirs / unusual non-image files / zero-byte files / corrupted images: `0`.
  - File extensions: `15,515` `.jpg`; actual decoded formats: `15,481` `JPEG` (`RGB`) + `34` `PNG` (`P` palette mode: `trash` 24, `battery` 6, `paper` 3, `white-glass` 1).
  - Non-default EXIF orientation (`!= 1`): `0`.
  - Dimensions: Width `51–888 px` (median `400`, mean `349.82`), Height `100–936 px` (median `384`, mean `351.71`), Aspect ratio `0.13–5.02` (median `1.0`).
  - Class imbalance: `clothes` (`5,325`, `34.32%`) vs `brown-glass` (`607`, `3.91%`), **8.77x** max/min ratio, normalized Shannon entropy `0.8761`.
  - Exact byte-level duplicates (also identical pixel-level): `18` groups (`37` files, `19` redundant copies):
    - `14` intra-class groups in `green-glass`
    - `1` intra-class group in `clothes`
    - `3` **cross-class** exact duplicate groups (`metal/metal459.jpg` == `white-glass/white-glass412.jpg`, `plastic/plastic159.jpg` == `white-glass/white-glass129.jpg`, `plastic/plastic556.jpg` == `white-glass/white-glass761.jpg`)
  - Potential near-duplicates (`dHash <= 4`, excluding exact byte matches): `3,512` pairs (`2,157` intra-class, `1,355` cross-class). Visual check confirmed grayscale dHash produces false positives across distinct white-background studio objects (e.g., centered battery vs bottles), while intra-class near-duplicates are heavily concentrated in `trash` (`1,104` pairs) and `green-glass` (`330` pairs).
- **Artifacts Generated**:
  - `src/utils/config.py`, `src/classification/dataset_audit.py`
  - `tests/test_dataset_audit.py` (1 passed)
  - `notebooks/01_dataset_audit.ipynb` (executed)
  - `results/classification/audit/dataset_inventory.csv`
  - `results/classification/audit/exact_duplicates.csv`
  - `results/classification/audit/pixel_duplicates.csv`
  - `results/classification/audit/potential_duplicates.csv`
  - `results/classification/audit/dataset_summary.json`
  - `results/classification/audit/dataset_audit_report.md`
  - `results/visualizations/classification/01_class_distribution.png`
  - `results/visualizations/classification/01_image_dimensions_analysis.png`
  - `results/visualizations/classification/01_representative_samples.png`
  - `results/visualizations/classification/01_duplicate_examples.png`

---

## Phase 2: Exploratory Data Analysis (EDA) — Completed (2026-11-28)
- **Key Verified Findings (`15,515` valid images)**:
  - **Dataset RGB Mean / Std**: `[0.658, 0.6162, 0.5856]` / `[0.2162, 0.2159, 0.2201]` (brighter than ImageNet `[0.485, 0.456, 0.406]` due to studio white backgrounds; keep ImageNet normalization for pretrained backbones).
  - **Strong Source / Resolution Bias**: `clothes` is `46.08%` `400x533` (plus `400x534`, median `0.0%` white background), whereas TrashNet-origin classes (`paper` `56.57%`, `plastic` `55.26%`, `metal` `53.32%`, `cardboard` `45.23%`, `white-glass` `36.13%`) are heavily `512x384`, and `trash` (`44.05%`) & `battery` (`40.21%`) are heavily `225x225` with high white-background ratios (`65.87%` and `59.13%` median white pixels).
  - **Image Quality Outliers**: `119` images with `min(w, h) < 150 px`, `859` files `< 3 KB`, `298` images with low sharpness (`Laplacian var < 50` at `224x224`, lowest median in `trash` at `143.24`), and `3,063` images with `>= 50%` near-white pixels.
  - **Duplicate & Leakage Refinement**: Filtering the `3,512` grayscale `dHash <= 4` candidates with `16x16` RGB `cosine >= 0.992` & `MAE <= 0.045` eliminated `1,773` studio false positives and left `1,739` candidate pairs (`15,175` clusters, `141` multi-image). However, inspecting Cluster 1 (`156` images) and Cluster 2 (`12` images) revealed transitive chaining across high-white-background images (`>80%` white pixels), proving Phase 3 near-duplicate grouping must use tighter thresholds or foreground-only similarity alongside exact hash deduplication.
- **Artifacts Generated**:
  - `src/classification/eda.py`
  - `tests/test_classification_eda.py` (2 total tests passed)
  - `notebooks/02_classification_eda.ipynb` (executed)
  - `results/classification/eda/eda_image_metrics.csv`
  - `results/classification/eda/verified_near_duplicates.csv`
  - `results/classification/eda/leakage_clusters.csv`
  - `results/classification/eda/eda_summary.json`
  - `results/classification/eda/eda_report.md`
  - `results/visualizations/classification/02_per_class_dimensions_and_bias.png`
  - `results/visualizations/classification/02_color_and_background_analysis.png`
  - `results/visualizations/classification/02_duplicate_and_leakage_analysis.png`
  - `results/visualizations/classification/02_interclass_visual_comparison.png`

---

## Phase 6: ResNet50 Transfer Learning — Completed (2026-11-28)
- **Environment**: Required Phase 6 packages were already installed; added `requirements.txt` with pinned project dependencies. CUDA was verified and training ran on the RTX 4060 Laptop GPU using mixed precision.
- **Training**: ImageNet-pretrained ResNet50, 224×224 inputs, batch size 32, seed 42; trained the classifier head for 4 epochs, then fine-tuned `layer4` and the head for 8 epochs.
- **Checkpoint selection**: Best validation accuracy was `97.84%` at epoch 11 (fine-tuning phase), on the validation split only.
- **Held-out test result** (`2,351` images): accuracy `97.83%`; macro precision `97.17%`; macro recall `97.40%`; macro F1 `97.27%`; weighted F1 `97.83%`.
- **Runtime**: `4.4` minutes of training; model-only forward latency approximately `1.09 ms/image`; checkpoint size `90.08 MB`.
- **Artifacts**:
  - `src/classification/train_resnet50.py`
  - `models/classification/resnet50_best.pt`
  - `models/classification/resnet50_training_history.csv`
  - `models/classification/resnet50_training_curves.png`
  - `models/classification/resnet50_test_metrics.json`
  - `models/classification/resnet50_test_classification_report.csv`
  - `models/classification/resnet50_test_confusion_matrix.csv`
  - `models/classification/resnet50_test_confusion_matrix.png`
  - `models/classification/resnet50_report.md`
- **Validation**: GPU model forward pass succeeded; `tests/test_preprocessing.py` passed (`2 passed`). Pylance reported no errors in the changed Python files.
- **Status at entry date**: EfficientNetB0 training had not yet been run; it was subsequently completed in the final classification completion section below.

---

## Final Classification Completion — EfficientNetB0 (2026-11-29)
- **Training**: ImageNet-pretrained EfficientNetB0 trained on the same fixed 10,823 / 2,319 / 2,351 train/validation/test manifests as ResNet50. Used batch size 32, 224×224 input, seed 42, CUDA mixed precision, four classifier-head epochs followed by eight final-feature-block fine-tuning epochs. Best checkpoint selected by validation accuracy at fine-tune epoch 11 (96.68%). The held-out test set was not used for selection.
- **Held-out test**: 96.8949% accuracy, 95.8045% macro F1, 96.8873% weighted F1 on 2,351 images. Training time 422.32 seconds. Checkpoint size 15.64 MiB. Original-run model-forward latency 0.789 ms/image.
- **Artifacts**: EfficientNet checkpoint, config, metadata/class map, history including LR, curves, test metrics/report, confusion matrix CSV/PNG, and model report saved under `models/classification/`.
- **Inference verification**: Both saved checkpoints loaded on CPU/CUDA; top-3 predictions succeeded; fresh Python process CPU predictions matched. Evidence: `results/classification/final_audit/checkpoint_inference_verification.json`.
- **Comparison**: Both models re-evaluated against the same held-out test manifest and paired predictions saved under `results/classification/comparison/`. ResNet50 leads on accuracy and macro F1; EfficientNetB0 is smaller. ResNet50 is selected for overall performance.
- **Test suite**: Final run results saved at `results/classification/final_audit/pytest_full_final.log`.
- **External media**: Actual external image/video generalization remains unverified; the next media/application stage should use unseen footage and images. The reusable video module supports sampled-frame predictions, annotations, MP4 output, and timestamp/model CSV reporting. It remains whole-frame classification, not object detection.
- **Documentation**: Added `README.md` and refreshed `CLASSIFICATION_FINAL_AUDIT.md`.
- **Scope boundary**: No TACO download, YOLO work, detection integration, or Streamlit application development was performed.

---

## Streamlit Classification Application — Implemented (2026-11-29)
- **Application**: Added a modular Streamlit UI in `app/` with Dashboard, Image Classification, Batch Classification, Video Classification, Model Comparison, Analytics, and Object Detection placeholder pages.
- **Model services**: Lazy `ModelManager` discovers both existing checkpoints and caches loaded classifiers by checkpoint/device. The app reuses `WasteClassifier` and `classify_video`; no model was retrained or overwritten. ResNet50 remains the default.
- **Features**: Single image predictions show class, confidence, top-3, full probability distribution, and timing. Optional same-image comparison checks class order. Batch uploads run in bounded chunks and export CSV. Video mode samples frames and provides annotated MP4/CSV downloads with timestamp/model information.
- **Analytics**: Model evaluation data is distinct from runtime SQLite records. Only prediction metadata is stored; uploaded media is not persisted.
- **Detection**: Placeholder only, clearly marked unavailable; no TACO/YOLO actions or fabricated detections.
- **Verification**: `python -m compileall -q app src/classification/inference.py` passed; final `python -m pytest -v` passed (15 passed, 8 existing deprecation warnings). Streamlit `AppTest` visited all seven pages without exceptions. Both app model services classified two images successfully. Streamlit server health returned HTTP 200; browser access host was unavailable, so no visual browser walkthrough was possible.
- **Remaining verification**: UI image/batch/video uploads were not exercised through a browser. Core model inference and video services had previously passed saved-checkpoint smoke tests; external-media generalization remains NOT VERIFIED.
- **Launch**: `python -m streamlit run app/main.py`.

---

## Detection Dataset Audit — Completed (2026-11-29)
- **Scope**: Added a strictly read-only COCO audit for `datasets/detection/taco-trash-dataset/`. No images, annotations, checkpoints, classification files, YOLO conversions, or training runs were changed.
- **Implementation**: Added `src/detection/dataset_audit.py`, `src/detection/visualization.py`, and `tests/test_detection_dataset_audit.py`. Detection paths were added to `src/utils/config.py` without coupling the detection code to the classification pipeline.
- **Dataset inventory**: The COCO file declares 1,500 images, 4,784 annotations, and 60 categories. All referenced images exist and decode; every image has at least one annotation.
- **Validation findings**: 4,619 annotations are valid against both decoded image dimensions and COCO values; 165 annotations extend outside decoded image dimensions, including 7 that also extend outside COCO dimensions. There are 152 decoded-image/COCO dimension mismatches, mainly swapped width/height metadata. Image IDs and filenames have no duplicates; annotation IDs contain 2 duplicate records. No invalid category IDs, malformed boxes, nonpositive box sizes, or unknown image IDs were found.
- **Artifacts**: Results, validation rows, inventory, category distribution, read-only report, and five requested charts are saved under `results/detection/audit/`. Representative samples draw only coordinates validated against actual decoded image dimensions.
- **Tests**: Targeted synthetic COCO audit tests passed (`2 passed`). The complete project suite passed (`17 passed`, with 8 existing plotting deprecation warnings).
- **Scope boundary**: YOLO training and dataset conversion remain intentionally unstarted.

---

## TACO Detection Dataset Cleaning & Validation — Completed (2026-11-29)
- **Scope**: Investigated all `152` dimension mismatches, visually validated alignment, implemented `src/detection/dataset_cleaning.py`, generated cleaned dataset `datasets/detection/taco-cleaned/`, re-audited with `src/detection/dataset_audit.py`, and added unit tests in `tests/test_detection_dataset_cleaning.py`. Original `datasets/detection/taco-trash-dataset/` was not modified.
- **Phase 1 Investigation**: All `152` raw-decoded dimension mismatches (`149` EXIF orientation `6`, `3` EXIF orientation `8`) had swapped raw `(width, height)` relative to COCO metadata; after `ImageOps.exif_transpose`, `1,500 / 1,500` images match COCO `width` and `height` and all annotation coordinates align with EXIF-normalized dimensions. No coordinate scaling was applied.
- **Phase 2 Visual Validation**: Saved `12` annotated review images (`correctly_aligned`, `exif_orientation_cases`, `outside_boundary_candidates`) and `review_manifest.csv` under `results/detection/cleaning_review/`.
- **Phase 3 Cleaning**: Materialized `1,500` images under `datasets/detection/taco-cleaned/data/images/` (hard links with copy fallback) and wrote cleaned `annotations.json` preserving all `60` categories and `1,500` image IDs. Applied `9` logged repairs (`7` boundary/segmentation clips to `[0, width] x [0, height]` and `2` duplicate annotation-ID reassignments: `309 -> 4784`, `4040 -> 4785`).
- **Exact Counts**: Retained annotations `4,784`; corrected annotations `9`; excluded annotations `0`; images requiring manual review `0`; remaining validation errors after re-audit `0`.
- **Artifacts**: Saved `cleaning_report.md`, `correction_log.csv`, `exclusion_log.csv`, `cleaning_summary.json`, and `before_after_summary.json` under `results/detection/cleaning/`, and full re-audit outputs under `results/detection/cleaned_audit/`.
- **Scope boundary**: No YOLO conversion, train/val/test splitting, or model training was performed.

---

## TACO YOLO11 Dataset Preparation — Completed (2026-11-29)
- **Implementation**: Added `src/detection/coco_to_yolo.py` and `tests/test_coco_to_yolo.py`, plus `TACO_YOLO_DATASET_DIR` and `DETECTION_YOLO_PREP_RESULTS_DIR` in `src/utils/config.py`.
- **Split strategy**: Image-level iterative multilabel stratification (`70% / 20% / 10%`, seed `42`), preserving relative `batch_X/<filename>` paths to prevent cross-batch filename collisions.
- **Exact Counts**:
  - `train`: `1,050` images, `3,363` annotations (`59 / 60` categories; `Plastified paper bag` has `0` annotations in TACO)
  - `val`: `300` images, `927` annotations (`56 / 60` categories; absent: `Battery`, `Carded blister pack`, `Other plastic cup`, `Plastified paper bag`)
  - `test`: `150` images, `494` annotations (`46 / 60` categories; `14` rare/zero-count categories absent)
- **Validation**: `4,784 / 4,784` COCO boxes reconciled with YOLO label lines (`max_bbox_pixel_error = 3.7e-05` px); `0` duplicate image IDs or paths across splits, `0` missing/orphan labels, `0` invalid class IDs or out-of-range coordinates.
- **Artifacts**: Generated `datasets/detection/taco-yolo/` (`images/`, `labels/`, `data.yaml`, `category_mapping.json`, `split_manifests/`) and `results/detection/yolo_preparation/` (`conversion_report.md`, `conversion_summary.json`, `category_split_distribution.csv`, `visual_verification_manifest.csv`, and 5 COCO-vs-YOLO comparison images).
- **Scope boundary**: No YOLO11 training or model integration was performed; source datasets remain unmodified.

---

## TACO YOLO11 Training & Evaluation — Completed (2026-11-30)
- **Implementation**: Added `src/detection/train_yolo.py` and `tests/test_yolo_training.py`; added `DETECTION_MODELS_DIR` and `DETECTION_TRAINING_RESULTS_DIR` to `src/utils/config.py`. Installed `ultralytics 8.4.221` without modifying PyTorch `2.11.0+cu128` or Torchvision `0.26.0+cu128`.
- **Training Configuration**: `imgsz=640`, `epochs=100`, `batch=8`, `device=0` (`NVIDIA GeForce RTX 4060 Laptop GPU`, `8.0 GB` VRAM), `workers=2`, `seed=42`, `patience=20`, `pretrained=True`, `deterministic=True`. Zero CUDA OOM errors occurred (`failed_runs: []`).
- **YOLO11n**: Stopped early at epoch `67` (`3697.69 s`). Best checkpoint: `models/detection/yolo11n/weights/best.pt` (`5.25 MB`, `2,619,220` params). Validation `mAP50=0.1810`, `mAP50-95=0.1461`; Held-out Test `mAP50=0.2225`, `mAP50-95=0.1891`, `Precision=0.5054`, `Recall=0.2061`, `Inference=5.71 ms/img`. Test support: `46` classes with GT, `13` with no GT and no predictions, `1` (`Pizza box`) with no GT and `1` false-positive prediction.
- **YOLO11s**: Completed `100` epochs (`3956.79 s`). Best checkpoint: `models/detection/yolo11s/weights/best.pt` (`18.31 MB`, `9,451,012` params). Validation `mAP50=0.1981`, `mAP50-95=0.1642`; Held-out Test `mAP50=0.2445`, `mAP50-95=0.2049`, `Precision=0.6549`, `Recall=0.1908`, `Inference=7.17 ms/img`. Test support: `46` classes with GT, `14` with no GT and no predictions, `0` prediction-only classes.
- **Model Selection**: Selected `yolo11s` based on higher held-out test `mAP50-95` (`0.2049` vs `0.1891`) and `mAP50` (`0.2445` vs `0.2225`).
- **Artifacts**: Saved training runs, `best.pt`/`last.pt`, confusion matrices, PR/F1 curves, and test prediction visualizations under `models/detection/`; saved `training_report.md`, `model_comparison.csv`, `model_comparison.json`, `training_summary.json`, and per-class test CSVs under `results/detection/training/`.
- **Scope boundary**: No classification models were modified and no detection-to-app integration was started.

---

## Streamlit Full Integration (Classification + YOLO11 Detection) — Completed (2026-11-30)
- **Detection Inference**: Added `src/detection/inference.py` (`WasteDetector`, `draw_detections`, `detect_video`) reusing `ultralytics.YOLO` for image and sampled-frame video detection with EXIF orientation normalization and graceful error handling.
- **Application Services & Caching**: Added `app/core/detection_model_manager.py` (`DetectionModelManager` with lazy loading and `(checkpoint, device)` caching) and `app/services/detection_service.py` (`DetectionService`), registered via `@lru_cache` in `app/core/service_registry.py` and `@st.cache_resource` in `app/main.py`. `YOLO11s` is the default detection model, switchable with `YOLO11n`.
- **Streamlit Pages**:
  - Updated `app/pages/object_detection.py` with Image Detection and Video Detection tabs, model switcher (`YOLO11s` / `YOLO11n`), confidence threshold slider, bounding box + label + confidence visualization, detections table, and annotated MP4/CSV downloads.
  - Updated `app/pages/model_comparison.py` and `app/services/model_comparison_service.py` to display both Classification (`ResNet50` vs `EfficientNetB0`) and Object Detection (`YOLO11n` vs `YOLO11s`) held-out test metrics, per-class AP tables, confusion matrices, PR/F1 curves, and training curves.
  - Updated `app/pages/analytics.py` and `app/pages/dashboard.py` to include detection evaluation metrics and detection model status alongside preserved classification workflows.
- **Verification**: Added `tests/test_detection_integration.py` (`4 passed`, including real `ResNet50`/`EfficientNetB0` inference, `YOLO11s`/`YOLO11n` inference, model switching, image upload, video detection, missing checkpoint handling, and `AppTest` across all 7 Streamlit pages). Full suite `python -m pytest -v` passed.

---

## Streamlit UI/UX SaaS Redesign — Completed (2026-11-30)
- **Theme & Navigation**: Added `app/ui/theme.py` and `app/ui/components.py` with a dark environmental-tech palette (`#0D1411` / `#141F19` / `#1C2921` / `#35D399` / `#B7E36A`), `Inter`/`Manrope` typography, collapsed/hidden sidebar, and a persistent horizontal top navigation bar (`Overview`, `Classification`, `Batch Analysis`, `Object Detection`, `Video Analysis`, `Model Intelligence`).
- **Redesigned Pages**:
  - `app/pages/dashboard.py` (Overview): Hero section with CTAs and inline neural-vision SVG, 4-card Model Intelligence summary with friendly status pills (no internal checkpoint paths), held-out test performance preview, and 4 quick-action workspace cards.
  - `app/pages/image_classification.py` (Classification): Two-column upload/preview workspace with hero prediction card, top-3 metrics, probability distribution chart, and optional ResNet50 vs EfficientNetB0 comparison.
  - `app/pages/object_detection.py` (Object Detection): Annotated image centerpiece, YOLO11s/YOLO11n selector, confidence slider, per-class object count bar chart, and detections table.
  - `app/pages/batch_classification.py` (Batch Analysis) & `app/pages/video_classification.py` (Video Analysis): Consistent dark-theme upload zones, progress/summary KPIs, unified video mode supporting both YOLO11 detection and frame classification, and MP4/CSV downloads.
  - `app/pages/model_comparison.py` (Model Intelligence): Dedicated held-out test benchmarks for Classification and Detection (with confusion matrices, PR/F1 curves, training curves, and 60-class AP tables) plus Runtime Telemetry.
- **Verification**: Updated `tests/test_detection_integration.py` to assert empty sidebar, no exposed checkpoint filenames on Overview, and error-free navigation across all 6 top-nav pages. Full suite `python -m pytest -v`: **33 passed**.

---

## Video Playback Fix (H.264 Transcoding) — Completed (2026-11-30)
- **Root Cause**: OpenCV `VideoWriter` with `mp4v` fourcc produces MPEG-4 Part 2 video, which browsers cannot decode inside HTML5 `<video>` elements (and therefore Streamlit's `st.video()`). The annotated video was written successfully but played as a black screen with 0:00 duration.
- **Fix**: Installed `imageio-ffmpeg==0.8.2` (bundles a portable FFmpeg binary on Windows, no system-wide install needed). Added a post-processing transcode step: OpenCV writes raw `_raw_annotated.mp4` → FFmpeg transcodes to H.264 (`libx264`, `yuv420p`, `-movflags +faststart`, even-dimension padding) → validated with `inspect_video_file()`.
- **Files Created**:
  - `src/utils/video_encoding.py`: `transcode_to_h264_mp4()` and `inspect_video_file()` utility functions.
- **Files Modified**:
  - `src/detection/inference.py` (`detect_video`): Writes raw mp4v to `_raw_annotated.mp4`, then transcodes to H.264 `annotated_video.mp4`, validates output.
  - `src/classification/video_inference.py`: Same H.264 transcode pattern for the classification video pipeline.
  - `app/pages/video_classification.py`: Uses `inspect_video_file()` for metadata display, `st.video(video_bytes, format="video/mp4")`, meaningful download filename `annotated_waste_detection.mp4`.
  - `requirements.txt`: Added `imageio-ffmpeg==0.8.2`.
  - `tests/test_detection_integration.py::test_detection_video_and_missing_checkpoint_handling`: Updated to verify H.264 output (frame count, duration, `ftyp` header), plus a real TACO image → MP4 → YOLO11s detection → H.264 roundtrip test.
- **Key Technical Details**:
  - `-movflags +faststart` moves the moov atom to the beginning of the file for streaming playback.
  - `-vf pad=ceil(iw/2)*2:ceil(ih/2)*2` ensures even dimensions required by libx264.
  - Streamlit's `st.video()` requires `format="video/mp4"` for explicit MIME type.
- **Verification**: Full suite `python -m pytest -v`: **33 passed** (51.42s), 0 failures, 8 warnings (all `MatplotlibDeprecationWarning`).

---

## Video Smooth Playback & FPS Separation Fix — Completed (2026-11-30)
- **Root Cause**: Both `detect_video()` (`src/detection/inference.py`) and `classify_video()` (`src/classification/video_inference.py`) conflated detection/classification sampling rate with output video playback FPS:
  1. `VideoWriter` was initialized with `1.0 / interval_seconds` FPS (e.g., `1.0 FPS` for `1.0s` interval) instead of the original video's FPS.
  2. Only sampled frames were written to `VideoWriter`, dropping all intermediate frames and causing choppy/laggy playback.
- **Fix**:
  - `src/detection/inference.py`: Added `WasteDetector.predict_pil()` to eliminate per-frame temporary PNG disk I/O during video detection. Updated `detect_video()` to write every original frame `0..N-1` at the original video FPS, running YOLO11 only on sampled frames (`frame_idx % step == 0`) and keeping non-sampled frames unannotated. Records `video_processing_summary.json` (original/output FPS, frame counts, analyzed frames, avg inference ms, total processing time, original/output duration).
  - `src/classification/video_inference.py`: Updated `classify_video()` to preserve all original frames at original FPS in a second pass after batched classification, annotating only sampled frames and writing `video_processing_summary.json`.
  - `src/utils/video_encoding.py`: Updated `transcode_to_h264_mp4()` with optional `source_video_path` to mux original audio (`-map 1:a? -c:a aac -shortest`) when present while keeping video-only inputs working cleanly.
  - `app/pages/video_classification.py`: Displays `video_processing_summary.json` metrics (Output/Original FPS, Output/Original Frames, Frames Analyzed & Avg Inference Time, Duration & Processing Time) alongside the video player.
  - `tests/test_detection_integration.py` & `tests/test_video_inference.py`: Verified output frame count == original frame count, output FPS == original FPS, output duration == original duration, and `video_processing_summary.json` metrics.

