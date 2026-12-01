from pathlib import Path

from src.utils.config import MODELS_DIR, PROJECT_ROOT

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = MODELS_DIR / "classification"
DETECTION_MODEL_DIR = MODELS_DIR / "detection"
RESULTS_DIR = PROJECT_ROOT / "results" / "classification"
DETECTION_RESULTS_DIR = PROJECT_ROOT / "results" / "detection" / "training"
ANALYTICS_DB = PROJECT_ROOT / "results" / "application_analytics.sqlite3"
DEFAULT_MODEL = "resnet50"
MODEL_CHECKPOINTS = {
    "ResNet50": MODEL_DIR / "resnet50_best.pt",
    "EfficientNetB0": MODEL_DIR / "efficientnet_b0_best.pt",
}
MODEL_KEYS = {"ResNet50": "resnet50", "EfficientNetB0": "efficientnet_b0"}
DEFAULT_DETECTION_MODEL = "YOLO11s"
COCO_DETECTION_MODEL_NAME = "YOLO11s (COCO)"
COCO_DETECTION_MODEL_SOURCE = "yolo11s.pt"
COCO_DETECTION_MODEL_KEY = "yolo11s-coco"
DETECTION_MODEL_CHECKPOINTS = {
    "YOLO11s": DETECTION_MODEL_DIR / "yolo11s" / "weights" / "best.pt",
    "YOLO11n": DETECTION_MODEL_DIR / "yolo11n" / "weights" / "best.pt",
}
DETECTION_MODEL_KEYS = {"YOLO11s": "yolo11s", "YOLO11n": "yolo11n"}
VIDEO_EXTENSIONS = ["mp4", "avi", "mov", "mkv"]
IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"]
