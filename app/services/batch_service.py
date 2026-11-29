from app.services.classification_service import ClassificationService


class BatchService:
    def __init__(self, classification: ClassificationService) -> None:
        self.classification = classification

    def classify(self, uploads, model_name="ResNet50", progress=None):
        return self.classification.predict_uploads(uploads, model_name=model_name, progress=progress)
