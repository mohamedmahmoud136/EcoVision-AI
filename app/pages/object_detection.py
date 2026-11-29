from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from app.config import IMAGE_EXTENSIONS
from app.ui.components import render_section_header


def render(detection_service, available_models: list[str], analytics) -> None:
    render_section_header(
        "Object Detection Workspace",
        "Multi-Object Waste Detection (YOLO11)",
        "Detect, localize, and count litter across 60 TACO categories.",
    )

    if not available_models:
        st.error("No detection checkpoints are currently available.")
        return

    c_model, c_conf, c_up = st.columns([1.0, 1.0, 1.8])
    selected_model = c_model.selectbox("Detection model", available_models, index=0, key="det_model")
    conf_threshold = c_conf.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.25, step=0.05, key="det_conf")
    upload = c_up.file_uploader("Upload an image for detection", type=IMAGE_EXTENSIONS, key="det_image_upload")

    run_clicked = st.button("Detect Waste Objects", type="primary", use_container_width=True, disabled=upload is None, key="det_image_run")

    if not upload:
        st.markdown(
            '<div class="sw-card" style="text-align:center; padding:56px 24px;">'
            '<strong>Upload an image to run YOLO11 object detection</strong>'
            '<p class="sw-muted" style="margin-top:6px;">Bounding boxes, class labels, confidence scores, and per-class object counts will appear here.</p>'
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
