from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from app.config import IMAGE_EXTENSIONS
from app.ui.components import render_section_header


def render(service, analytics, models: list[str]) -> None:
    render_section_header(
        "Image Classification",
        "Waste Image Classification",
        "Upload an image to identify its waste category using deep learning classification models.",
    )
    st.caption("ResNet50 and EfficientNetB0 · Garbage Classification dataset · 12 waste categories")

    left, right = st.columns([1.0, 1.35], gap="large")
    with left:
        default_idx = models.index("ResNet50") if "ResNet50" in models else 0
        model = st.selectbox("Model", models, index=default_idx, key="cls_model")
        compare = st.checkbox("Compare ResNet50 vs EfficientNetB0", key="cls_compare")
        upload = st.file_uploader("Upload a waste image", type=IMAGE_EXTENSIONS, key="cls_upload")
        run_clicked = st.button("Classify Image", type="primary", use_container_width=True, disabled=upload is None)

    with right:
        if not upload:
            st.markdown(
                '<div class="sw-card" style="text-align:center; padding:48px 24px;">'
                '<strong>No image selected</strong>'
                '<p class="sw-muted" style="margin-top:6px;">Upload a JPG, PNG, or WEBP image on the left to inspect predictions and class probabilities.</p>'
                '</div>',
                unsafe_allow_html=True,
            )
            return

        try:
            with Image.open(upload) as raw_img:
                image = ImageOps.exif_transpose(raw_img).convert("RGB")
            st.image(image, caption=f"{upload.name} · {image.width}×{image.height} px", use_container_width=True)
        except Exception as exc:
            st.error(f"Could not decode this image: {exc}")
            return

        if run_clicked:
            with st.spinner(f"Analyzing image with {model}…"):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / (Path(upload.name).name or "image.png")
                    path.write_bytes(upload.getvalue())
                    result = service.predict_image(path, model)
                    outputs = (
                        {name: service.predict_image(path, name) for name in ("ResNet50", "EfficientNetB0")}
                        if compare
                        else None
                    )
            analytics.record(model, "image", result)
            if result["status"] != "ok":
                st.error(result.get("error", "Image prediction failed."))
                return

            device_name = service.manager.get(model).device
            st.markdown(
                f'<div class="sw-card-surface" style="margin:12px 0;">'
                f'<div class="sw-eyebrow">PREDICTION RESULT</div>'
                f'<div style="display:flex; justify-content:space-between; align-items:baseline;">'
                f'<span style="font-size:1.6rem; font-weight:800; color:#35D399;">{result["predicted_class"].upper()}</span>'
                f'<span style="font-size:1.3rem; font-weight:700;">{result["confidence"]:.1%}</span></div>'
                f'<div class="sw-muted" style="font-size:0.82rem; margin-top:6px;">'
                f'Model: {model} · Inference: {result["inference_ms_per_image"]:.2f} ms · Device: {device_name}</div></div>',
                unsafe_allow_html=True,
            )

            top_cols = st.columns(3)
            for idx, item in enumerate(result["top_k"][:3]):
                top_cols[idx].metric(f"#{idx + 1} {item['class_name']}", f"{item['confidence']:.1%}")

            dist_df = (
                pd.DataFrame([{"Class": k, "Probability": v} for k, v in result["probability_distribution"].items()])
                .sort_values("Probability", ascending=False)
            )
            st.caption("Probability distribution")
            st.bar_chart(dist_df.set_index("Class")["Probability"])
            with st.expander("Full class probability table"):
                st.dataframe(dist_df, hide_index=True, use_container_width=True)

            if outputs:
                if outputs["ResNet50"].get("status") == "ok" and outputs["EfficientNetB0"].get("status") == "ok":
                    if service.manager.get("ResNet50").class_names != service.manager.get("EfficientNetB0").class_names:
                        st.error("Model class mappings differ; comparison was stopped.")
                    else:
                        st.subheader("Dual-Model Comparison")
                        comp_df = pd.DataFrame(
                            [
                                {
                                    "Model": name,
                                    "Prediction": r["predicted_class"],
                                    "Confidence": f"{r['confidence']:.2%}",
                                    "Inference (ms)": round(r["inference_ms_per_image"], 2),
                                }
                                for name, r in outputs.items()
                            ]
                        )
                        st.dataframe(comp_df, hide_index=True, use_container_width=True)
                        agree = outputs["ResNet50"]["predicted_class"] == outputs["EfficientNetB0"]["predicted_class"]
                        st.caption("Both models agree on the top class." if agree else "Models produced different top predictions.")
