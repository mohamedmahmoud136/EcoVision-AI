from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import streamlit as st

import app.config as app_config
import app.core.detection_model_manager as detection_model_manager
import app.core.service_registry as service_registry
import src.detection.inference as detection_inference

for _mod in (
    app_config,
    detection_inference,
    detection_model_manager,
    service_registry,
):
    importlib.reload(_mod)

from app.pages import (
    batch_classification,
    dashboard,
    image_classification,
    model_comparison,
    object_detection,
    video_classification,
)
from app.services.analytics_service import AnalyticsService
from app.services.batch_service import BatchService
from app.services.classification_service import ClassificationService
from app.services.detection_service import DetectionService
from app.services.model_comparison_service import ModelComparisonService
from app.services.video_service import VideoService
from app.ui import components as ui_components
from app.ui import theme as ui_theme

for _mod in (
    ui_theme,
    ui_components,
    dashboard,
    image_classification,
    batch_classification,
    object_detection,
    video_classification,
    model_comparison,
):
    importlib.reload(_mod)


def _service_code_signature() -> str:
    digest = hashlib.sha256()
    for module in (
        app_config,
        detection_inference,
        detection_model_manager,
        service_registry,
    ):
        module_path = Path(module.__file__)
        digest.update(str(module_path).encode("utf-8"))
        digest.update(module_path.read_bytes())
    return digest.hexdigest()


st.set_page_config(
    page_title="Smart Waste AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)
ui_theme.inject_theme()


# Streamlit hashes this argument so reloaded dependencies invalidate cached services.
@st.cache_resource(max_entries=1)
def get_app_services(service_code_signature: str):  # pyright: ignore[reportUnusedParameter]
    manager = service_registry.get_model_manager()
    det_manager = service_registry.get_detection_model_manager()
    classifier = ClassificationService(manager)
    detector = DetectionService(det_manager)
    return (
        manager,
        det_manager,
        classifier,
        detector,
        BatchService(classifier),
        VideoService(manager),
        AnalyticsService(app_config.ANALYTICS_DB),
        ModelComparisonService(),
    )


manager, det_manager, classification, detection, batch, video, analytics, comparison = get_app_services(
    _service_code_signature()
)
page = ui_components.render_top_nav("Overview")

available = manager.available_models()
det_available = det_manager.selectable_models()

if page == "Overview":
    dashboard.render(manager, analytics, det_manager, comparison)
elif page == "Classification":
    if available:
        image_classification.render(classification, analytics, available)
    else:
        st.error("No classification checkpoints are currently available.")
elif page == "Batch Analysis":
    if available:
        batch_classification.render(batch, analytics, available)
    else:
        st.error("No classification checkpoints are currently available.")
elif page == "Object Detection":
    object_detection.render(detection, det_available, analytics)
elif page == "Video Analysis":
    video_classification.render(video, available, analytics, detection, det_available)
else:
    model_comparison.render(comparison, analytics)
