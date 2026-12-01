from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from app.config import COCO_DETECTION_MODEL_NAME, IMAGE_EXTENSIONS
from app.core.detection_model_manager import DetectionModelLoadError
from app.ui.components import render_section_header


def render(detection_service, available_models: list[str], analytics) -> None:
    render_section_header(
        "Detection Workspace",
        "Intelligent Object Detection",
        "Choose between specialized waste detection and general object recognition.",
    )

    taco_models = [name for name in available_models if name != COCO_DETECTION_MODEL_NAME]
    mode_labels = {
        "Waste Detection (TACO)": "Waste Detection - TACO",
        "General Object Detection (COCO)": "General Object Detection - COCO",
    }
    mode = st.radio(
        "Detection mode",
        ("Waste Detection (TACO)", "General Object Detection (COCO)"),
        format_func=lambda value: mode_labels[value],
        horizontal=True,
        key="det_mode",
    )

    c_model, c_conf, c_up = st.columns([1.0, 1.0, 1.8])
    if mode == "Waste Detection (TACO)":
        if not taco_models:
            st.error("No TACO-trained detection checkpoints are currently available.")
            return
        default_model = "YOLO11s" if "YOLO11s" in taco_models else taco_models[0]
        selected_model = c_model.selectbox(
            "TACO detection model",
            taco_models,
            index=taco_models.index(default_model),
            key="det_model",
        )
        dataset_name = "TACO"
        model_description = (
            "Custom-trained YOLO11 waste detectors developed with the TACO dataset. "
            "Choose YOLO11n or YOLO11s; TACO class IDs and names remain distinct from COCO."
        )
    else:
        selected_model = COCO_DETECTION_MODEL_NAME
        dataset_name = "COCO"
        model_description = (
            "Detect everyday objects using the official YOLO11s model pretrained on COCO. "
            "This model is not part of the custom TACO waste-detection training pipeline."
        )
        c_model.markdown("**Model**  \nYOLO11s · COCO pretrained")

    conf_threshold = c_conf.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05, key="det_conf")
    upload = c_up.file_uploader("Upload an image for detection", type=IMAGE_EXTENSIONS, key="det_image_upload")

    try:
        with st.spinner(
            "Loading COCO weights (first use downloads automatically)…"
            if selected_model == COCO_DETECTION_MODEL_NAME
            else "Loading TACO detector…"
        ):
            selected_detector = detection_service.manager.get(selected_model)
    except DetectionModelLoadError as exc:
        st.error(str(exc))
        return
    except (FileNotFoundError, KeyError) as exc:
        st.error(f"Could not load the selected detection model: {exc}")
        return

    st.markdown(
        f"**Model:** {selected_model} · **Dataset:** {dataset_name} · "
        f"**Classes:** {len(selected_detector.class_names)}"
    )
    st.caption(model_description)
    with st.expander(
        f"{dataset_name} class names ({len(selected_detector.class_names)})",
        expanded=mode == "General Object Detection (COCO)",
    ):
        st.write(", ".join(selected_detector.class_names))

    run_clicked = st.button(
        "Detect Waste Objects" if dataset_name == "TACO" else "Detect Objects",
        type="primary",
        use_container_width=True,
        disabled=upload is None,
        key="det_image_run",
    )

    if not upload:
        st.markdown(
            '<div class="sw-card" style="text-align:center; padding:56px 24px;">'
            '<strong>Upload an image to run object detection</strong>'
            '<p class="sw-muted" style="margin-top:6px;">Bounding boxes, model-specific class labels, confidence scores, and per-class counts will appear here.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    if run_clicked:
        with st.spinner(f"Running {selected_model} detection…"):
            result = detection_service.detect_upload(upload, model_name=selected_model, conf=conf_threshold)
        analytics.record(selected_model, "detection_image", result)
        if result["status"] != "ok":
            st.error(result.get("error", "Detection failed."))
            return

        dets = result["detections"]
        class_counts = Counter(d["class_name"] for d in dets)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Detected Objects", result["detection_count"])
        k2.metric("Unique Classes", len(class_counts))
        k3.metric("Top Class", result["predicted_class"] or "None")
        k4.metric("Inference Time", f"{result['inference_ms_per_image']:.2f} ms")

        # Annotated image as visual centerpiece
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        st.image(result["annotated_image"], caption=f"{selected_model} Annotated Detections ({result['detection_count']} objects)", use_container_width=True)

        col_orig, col_counts = st.columns([1.0, 1.0], gap="large")
        with col_orig:
            with st.expander("View original image", expanded=False):
                with Image.open(upload) as raw_img:
                    st.image(ImageOps.exif_transpose(raw_img).convert("RGB"), caption=upload.name, use_container_width=True)
        with col_counts:
            if class_counts:
                st.caption("Object counts by class")
                counts_df = pd.DataFrame(
                    [{"Class": name, "Count": count} for name, count in class_counts.most_common()]
                )
                st.bar_chart(counts_df.set_index("Class")["Count"])

        if dets:
            st.subheader("Detected Objects")
            det_df = pd.DataFrame(
                [
                    {
                        "Class": d["class_name"],
                        "Confidence": f"{d['confidence']:.2%}",
                        "BBox [x1, y1, x2, y2]": f"[{d['bbox'][0]:.1f}, {d['bbox'][1]:.1f}, {d['bbox'][2]:.1f}, {d['bbox'][3]:.1f}]",
                    }
                    for d in dets
                ]
            )
            st.dataframe(det_df, use_container_width=True, hide_index=True)
        else:
            st.info("No objects exceeded the selected confidence threshold.")
    else:
        with Image.open(upload) as raw_img:
            st.image(ImageOps.exif_transpose(raw_img).convert("RGB"), caption=f"Ready to analyze: {upload.name}", use_container_width=True)
