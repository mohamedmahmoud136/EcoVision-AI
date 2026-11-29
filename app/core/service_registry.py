from functools import lru_cache

from app.core.detection_model_manager import DetectionModelManager
from app.core.model_manager import ModelManager


@lru_cache(maxsize=1)
def get_model_manager() -> ModelManager:
    return ModelManager()


@lru_cache(maxsize=1)
def get_detection_model_manager() -> DetectionModelManager:
    return DetectionModelManager()
