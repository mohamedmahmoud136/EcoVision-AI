# Smart Waste AI — Final Classification Audit

**Audit date:** 2026-11-29  
**Scope:** Classification only. No TACO download, YOLO, object detection, detector integration, or Streamlit app work was performed.

## Overall status: READY WITH MINOR ISSUES

Both classifiers are trained, have saved checkpoints and complete held-out evaluation artifacts, and pass checkpoint/inference verification. ResNet50 is the selected model based on overall test performance. External image and real external video testing remains **NOT VERIFIED**; a later media testing stage should use genuinely unseen media. The video module was functionally exercised on generated clips made from a held-out test image.

## Status summary

| Requirement | Status | Evidence |
|---|---|---|
| Same 12-class split manifests and label mapping for both models | PASS | Shared `results/classification/splits/`; 10,823 train / 2,319 validation / 2,351 test; both checkpoints' mappings match the split summary |
| ResNet50 checkpoint and inference | PASS | Strict checkpoint load; CPU/CUDA inference; independent fresh-process prediction match |
| EfficientNetB0 pretrained training | PASS | ImageNet weights, head warmup then final feature-block fine-tuning, CUDA AMP, validation checkpointing and early stopping |
| EfficientNetB0 held-out evaluation | PASS | Full test metrics and artifacts under `models/classification/`; test data was not used for model selection |
| Same test-set model comparison | PASS | Both saved checkpoints re-evaluated on the 2,351-row test manifest; paired outputs saved |
| Image inference API for both models | PASS | `WasteClassifier` supports single/batch images, confidence, top-3, CPU and CUDA |
| Video frame inference | PASS | Both actual checkpoints processed a generated four-frame clip; timestamps, model names, CSV reports, annotated frames and MP4 outputs saved |
| External image generalization | NOT VERIFIED | No external image samples were supplied or tested |
| Real external video generalization | NOT VERIFIED | Smoke video was synthesized from an existing held-out dataset image; not external footage |
| Full test suite | PASS | 11 passed, 8 deprecation warnings; log at `results/classification/final_audit/pytest_full_final.log` |

## ResNet50

| Check | Status | Result |
|---|---|---|
| Checkpoint loads strictly; architecture and output dimension | PASS | ResNet50, 12 classes |
| Class mapping and preprocessing | PASS | Mapping matches split metadata; inference uses the training test transform (224×224, RGB, ImageNet normalization) |
| Evaluation mode | PASS | Loaded model is in `eval()` mode |
| CPU and CUDA inference | PASS | Both succeeded |
| Fresh-process prediction consistency | PASS | Predicted class and confidence matched within `1e-7` |
| Held-out test reproduction | PASS | 2,351 images; reproduced saved metrics |

Accuracy: **97.8307%**; macro precision **97.1743%**; macro recall **97.3974%**; macro F1 **97.2683%**; weighted F1 **97.8338%**. Best validation accuracy was 97.84% at epoch 11. Training time was 266.97 seconds; checkpoint size is 90.08 MiB. Original artifacts remain unchanged.

## EfficientNetB0

| Check | Status | Result |
|---|---|---|
| Architecture / ImageNet pretrained initialization | PASS | EfficientNetB0 with `EfficientNet_B0_Weights.DEFAULT` |
| Training stages | PASS | Four head epochs, then eight epochs with final feature block fine-tuned |
| GPU and memory-aware training | PASS | RTX 4060 Laptop GPU, batch 32, 224×224, CUDA AMP; peak-memory history recorded |
| Best checkpoint selection and early stopping | PASS | Validation accuracy selection; patience-based stopping is implemented; best was fine-tune epoch 11 at 96.68% validation accuracy |
| Same split and class map | PASS | Same manifests, class order, and label map as ResNet50 |
| CPU/CUDA loading and inference | PASS | Single CPU and batch CUDA predictions succeeded |
| Fresh-process consistency | PASS | Class and confidence matched within `1e-7` |

Accuracy: **96.8949%**; macro precision **95.6401%**; macro recall **96.0426%**; macro F1 **95.8045%**; weighted F1 **96.8873%**. Test support: **2,351**. Training time: **422.32 seconds**. Checkpoint size: **15.64 MiB**. The saved model-only forward latency from evaluation was **0.789 ms/image**.

EfficientNetB0 artifacts include `efficientnet_b0_best.pt`, `efficientnet_b0_training_config.json`, `efficientnet_b0_model_metadata.json`, training history and curves, test metrics, per-class report, confusion-matrix CSV/PNG, and `efficientnet_b0_report.md`, all under `models/classification/`.

## Evaluation and model comparison

Both models were evaluated from their saved checkpoints using the same untouched 2,351-image test manifest. Training code selects checkpoints using validation metrics; test results do not select models or tune hyperparameters. Train, validation, and test paths and leakage cluster IDs have no pairwise overlap.

| Model | Accuracy | Macro F1 | Weighted F1 | Training time | Checkpoint size | Full test pass on CUDA* |
|---|---:|---:|---:|---:|---:|---:|
| ResNet50 | 97.8307% | 97.2683% | 97.8338% | 266.97 s | 90.08 MiB | 4.91 ms/image |
| EfficientNetB0 | 96.8949% | 95.8045% | 96.8873% | 422.32 s | 15.64 MiB | 7.77 ms/image |

*Full test-pass timing includes the shared image loading/transforms and batch inference; the saved model-forward timings above isolate model execution and are not directly comparable to this end-to-end value.*

The models agree on **97.15%** of test images. ResNet50 is selected for overall performance because it has higher accuracy, macro F1, and weighted F1. EfficientNetB0 offers the smaller checkpoint.

Comparison outputs are under `results/classification/comparison/`: summary/table CSVs, paired per-image results, side-by-side per-class metrics, each model's confusion matrix, and a chart. Original metrics and checkpoints for both models were preserved.

## Inference and video verification

`src/classification.inference.WasteClassifier` loads either checkpoint based on its stored architecture, applies the shared RGB/EXIF-aware preprocessing, and returns a class, confidence, and top-3 scores for single or batch inputs. Both actual checkpoints passed CPU/CUDA and fresh-process checks. Evidence is saved in `results/classification/final_audit/checkpoint_inference_verification.json`.

`src/classification.video_inference.classify_video` samples at a configurable time interval, classifies complete frames, records timestamps and model identifiers, and writes annotated frame images, an annotated MP4, and a CSV report. Both models processed four sampled frames at 0.5-second intervals in the smoke test. Outputs are in `results/classification/final_audit/video_checkpoint_smoke/`. This is **whole-frame classification**, not detection or localization of multiple objects. External footage remains untested.

High confidence is a model softmax score and does not guarantee a correct prediction. For external testing, ground truth should be recorded only when known; unknown labels must remain unknown. The same samples should be passed to both models and agreement recorded.

## Tests, issues, and readiness

The full suite result is **11 passed, 8 warnings**. Warnings are existing Seaborn/Matplotlib `vert` deprecations and did not fail tests. Coverage includes dataset audit/EDA/splits, image loading and preprocessing, checkpoint loading, batch/top-3/confidence/error handling, varied image dimensions, video extraction/report/annotation, CPU compatibility, and missing paths/invalid parameters. Actual saved-checkpoint GPU and fresh-process checks were also executed separately.

No blocking classification implementation bug was found. The earlier missing video output-video capability was added; the module now saves annotated MP4 and identifies the model in each frame report.

External labeled images and actual external video remain missing verification artifacts. The model is ready for the next approved external-media/application stage, with generalization claims withheld until those samples are tested. The complete application remains out of scope.

---

## Application Integration Addendum (2026-11-29)

The classification model audit above is unchanged. Application integration reuses the verified checkpoints and inference modules and does not modify model weights or evaluation results.

| Application item | Status | Evidence |
|---|---|---|
| Modular Streamlit pages and navigation | PASS | `app/main.py` and seven page renderers; Streamlit `AppTest` visited all pages with zero exceptions |
| Lazy model discovery/cache and missing-checkpoint handling | PASS | `app/core/model_manager.py`; app service tests cover discovery, lazy loading, cache reuse and missing checkpoints |
| Single/batch image service and class-safe comparison | PASS | `app/services/classification_service.py`; existing `WasteClassifier` extended to return complete probability distribution |
| Video service and annotated video/CSV download path | PASS | Reuses `classify_video`; provides timestamps, model ID, MP4 and CSV; upload orchestration in `app/services/video_service.py` |
| Evaluation comparison page | PASS | Reads saved comparison metrics, per-class table, confusion matrix and training curves |
| Runtime analytics | PASS | Local SQLite stores prediction metadata only; uploaded media is not stored |
| Object Detection placeholder | PASS | Clearly unavailable; no detector, model registration, or fabricated results |
| Streamlit server startup/health | PASS | `python -m streamlit run app/main.py`; `/_stcore/health` returned HTTP 200 |
| Actual model service image batch | PASS | Both checkpoints classified two real dataset images through the app service and returned full 12-class distributions |
| Full suite after application additions | PASS | `python -m pytest -v`: 15 passed, 8 pre-existing plotting deprecation warnings; log at `results/classification/final_audit/pytest_application_final.log` |
| Browser visual testing / actual upload workflow | NOT VERIFIED | Browser access host was unavailable; `AppTest` did execute all pages without exceptions, but did not upload media through a browser. |
| External media generalization | NOT VERIFIED | Still requires genuinely unseen labeled images and external video footage. |

**Application launch:** `python -m streamlit run app/main.py`.
