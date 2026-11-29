"""Central configuration and path definitions for Smart-Waste-AI."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASETS_DIR = PROJECT_ROOT / "datasets"
CLASSIFICATION_RAW_DIR = (
    DATASETS_DIR / "classification" / "Garbage Classification" / "garbage_classification"
)
# Stage 2 (Future): TACO dataset directory — NOT yet downloaded.
DETECTION_RAW_DIR = DATASETS_DIR / "detection"
TACO_DATASET_DIR = DETECTION_RAW_DIR / "taco-trash-dataset"
TACO_CLEANED_DATASET_DIR = DETECTION_RAW_DIR / "taco-cleaned"
TACO_YOLO_DATASET_DIR = DETECTION_RAW_DIR / "taco-yolo"

MODELS_DIR = PROJECT_ROOT / "models"
DETECTION_MODELS_DIR = MODELS_DIR / "detection"
RESULTS_DIR = PROJECT_ROOT / "results"
DETECTION_RESULTS_DIR = RESULTS_DIR / "detection"
DETECTION_AUDIT_RESULTS_DIR = DETECTION_RESULTS_DIR / "audit"
DETECTION_CLEANING_RESULTS_DIR = DETECTION_RESULTS_DIR / "cleaning"
DETECTION_CLEANING_REVIEW_DIR = DETECTION_RESULTS_DIR / "cleaning_review"
DETECTION_CLEANED_AUDIT_RESULTS_DIR = DETECTION_RESULTS_DIR / "cleaned_audit"
DETECTION_YOLO_PREP_RESULTS_DIR = DETECTION_RESULTS_DIR / "yolo_preparation"
DETECTION_TRAINING_RESULTS_DIR = DETECTION_RESULTS_DIR / "training"
CLASSIFICATION_RESULTS_DIR = RESULTS_DIR / "classification"
AUDIT_RESULTS_DIR = CLASSIFICATION_RESULTS_DIR / "audit"
EDA_RESULTS_DIR = CLASSIFICATION_RESULTS_DIR / "eda"
SPLITS_DIR = CLASSIFICATION_RESULTS_DIR / "splits"
VISUALIZATIONS_DIR = RESULTS_DIR / "visualizations"
CLASSIFICATION_VIZ_DIR = VISUALIZATIONS_DIR / "classification"

RANDOM_SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if missing and return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path
