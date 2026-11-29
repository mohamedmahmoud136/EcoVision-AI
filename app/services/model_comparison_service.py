import json
from pathlib import Path

import pandas as pd

from app.config import DETECTION_RESULTS_DIR, RESULTS_DIR


class ModelComparisonService:
    def __init__(
        self,
        results_dir: Path = RESULTS_DIR,
        detection_results_dir: Path = DETECTION_RESULTS_DIR,
    ) -> None:
        self.results_dir = results_dir / "comparison"
        self.detection_results_dir = detection_results_dir

    def summary(self) -> dict:
        path = self.results_dir / "comparison_summary.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def metrics(self) -> pd.DataFrame:
        path = self.results_dir / "model_comparison.csv"
        return pd.read_csv(path, index_col=0) if path.exists() else pd.DataFrame()

    def per_class(self) -> pd.DataFrame:
        path = self.results_dir / "per_class_model_comparison.csv"
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    def detection_summary(self) -> dict:
        path = self.detection_results_dir / "training_summary.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def detection_metrics(self) -> pd.DataFrame:
        path = self.detection_results_dir / "model_comparison.csv"
        return pd.read_csv(path) if path.exists() else pd.DataFrame()

    def detection_per_class(self, model_key: str) -> pd.DataFrame:
        path = self.detection_results_dir / f"{model_key}_per_class_test_metrics.csv"
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
