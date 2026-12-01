from __future__ import annotations

import json
import shutil

import streamlit as st

from app.config import COCO_DETECTION_MODEL_NAME, VIDEO_EXTENSIONS
from app.ui.components import render_section_header
from src.utils.video_encoding import inspect_video_file


def render(video_service, cls_models: list[str], analytics, detection_service=None, det_models: list[str] | None = None) -> None:
    render_section_header(
        "Video Analysis",
        "Analyze Video with AI",
        "Analyze video content using AI-powered object detection. Identify objects across frames and visualize detection results.",
    )

    det_models = det_models or []
    modes = []
    if det_models and detection_service is not None:
        modes.append("Object Detection (YOLO11)")
    if cls_models:
        modes.append("Frame Classification (ResNet50 / EfficientNetB0)")
    if not modes:
        st.error("No classification or detection checkpoints are available for video analysis.")
        return

    mode = st.radio("Analysis mode", modes, horizontal=True, key="vid_mode")
    c1, c2, c3 = st.columns([1.0, 1.0, 1.0])
    if mode.startswith("Object Detection"):
        selected_model = c1.selectbox("Detection model", det_models, index=0, key="vid_det_model")
        detection_mode = c2.selectbox(
            "Detection processing",
            ["Smooth Tracking (ByteTrack)", "Fast Analysis (sampled frames)"],
            key="vid_det_processing",
            help="Smooth Tracking processes each frame sequentially for persistent IDs. Fast Analysis only detects sampled frames.",
        )
        conf = c3.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05, key="vid_det_conf")
        if detection_mode.startswith("Fast"):
            interval = st.number_input("Sampling interval (s)", min_value=0.1, max_value=60.0, value=1.0, step=0.1, key="vid_interval")
            analysis_mode = "fast"
            st.caption("Fast Analysis preserves every frame but annotates only sampled frames; it does not track objects between samples.")
        else:
            interval = 1.0
            analysis_mode = "smooth"
            st.caption("Smooth Tracking processes every original frame in order. Sampling is disabled so ByteTrack retains temporal continuity.")
    else:
        selected_model = c1.selectbox("Classification model", cls_models, index=0, key="vid_cls_model")
        interval = c2.number_input("Sampling interval (s)", min_value=0.1, max_value=60.0, value=1.0, step=0.1, key="vid_cls_interval")
        conf = None
        analysis_mode = "fast"

    if mode.startswith("Object Detection"):
        dataset_description = (
            "COCO · official pretrained general object detection"
            if selected_model == COCO_DETECTION_MODEL_NAME
            else "TACO · custom-trained waste detection"
        )
        st.caption(f"Detection mode: {dataset_description}. Results depend on the selected model and processing mode.")
    else:
        st.caption("Frame classification uses the selected ResNet50 or EfficientNetB0 waste-classification model.")

    upload = st.file_uploader("Upload a video file", type=VIDEO_EXTENSIONS, key="vid_upload")
    if not upload:
        st.markdown(
            '<div class="sw-card" style="text-align:center; padding:44px 24px;">'
            '<strong>Upload an MP4, AVI, MOV, or MKV video</strong>'
            '<p class="sw-muted" style="margin-top:6px;">The selected model and analysis mode determine how frames are analyzed. Download annotated MP4 video and CSV results.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    if st.button("Analyze Video", type="primary", width="stretch", key="vid_run"):
        try:
            processing_description = (
                "Processing every frame with ByteTrack"
                if mode.startswith("Object Detection") and analysis_mode == "smooth"
                else "Processing sampled frames"
            )
            with st.spinner(f"{processing_description} with {selected_model}…"):
                if mode.startswith("Object Detection"):
                    rows, frame, video_path, csv_path, temp_folder = detection_service.detect_video(upload, model_name=selected_model, interval=interval, conf=conf, analysis_mode=analysis_mode)
                    analytics_mode = "detection_video"
                    cols = ["timestamp_seconds", "model", "detection_count", "predicted_class", "confidence", "status"]
                else:
                    rows, frame, video_path, csv_path, temp_folder = video_service.classify(
                        upload, selected_model, interval
                    )
                    analytics_mode = "video"
                    cols = ["timestamp_seconds", "model", "predicted_class", "confidence", "status"]

            if not rows:
                st.warning("No decodable frames were found.")
                shutil.rmtree(temp_folder, ignore_errors=True)
                return

            for row in rows:
                analytics.record(selected_model, analytics_mode, row)

            st.dataframe(frame[cols], width="stretch", hide_index=True)
            if video_path.is_file() and video_path.stat().st_size > 0:
                video_meta = inspect_video_file(video_path)
                video_bytes = video_path.read_bytes()
                summary_path = video_path.parent / "video_processing_summary.json"
                if summary_path.is_file():
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Output FPS", f"{summary.get('output_fps', video_meta['fps']):.2f}", f"Orig {summary.get('original_fps', video_meta['fps']):.2f}")
                    m2.metric("Output Frames", f"{summary.get('output_frame_count', video_meta['frame_count'])}", f"Orig {summary.get('original_frame_count', video_meta['frame_count'])}")
                    m3.metric("Frames Analyzed", f"{summary.get('frames_analyzed', len(rows))}", f"{summary.get('avg_inference_ms', 0.0):.1f} ms/frame")
                    m4.metric("Duration", f"{summary.get('output_duration_seconds', video_meta['duration_seconds']):.2f}s", f"Proc {summary.get('total_processing_seconds', 0.0):.2f}s")
                st.caption(
                    f"Annotated video: {video_meta['frame_count']} frames · "
                    f"{video_meta['fps']:.2f} FPS · {video_meta['duration_seconds']:.2f}s · "
                    f"{video_meta['width']}×{video_meta['height']} px"
                )
                st.video(video_bytes, format="video/mp4")
                if mode.startswith("Object Detection"):
                    dl_name = (
                        "annotated_object_detection.mp4"
                        if selected_model == COCO_DETECTION_MODEL_NAME
                        else "annotated_waste_detection.mp4"
                    )
                else:
                    dl_name = "annotated_waste_classification.mp4"
                st.download_button("Download Annotated Video", video_bytes, dl_name, "video/mp4")
            else:
                st.error("Annotated video could not be generated or was empty.")
            st.download_button("Download Frame Report CSV", csv_path.read_bytes(), "video_predictions.csv", "text/csv")
            shutil.rmtree(temp_folder, ignore_errors=True)
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")
