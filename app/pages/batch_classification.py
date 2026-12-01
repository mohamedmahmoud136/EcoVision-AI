from __future__ import annotations

import pandas as pd
import streamlit as st

from app.config import IMAGE_EXTENSIONS
from app.ui.components import render_section_header


def render(batch_service, analytics, models: list[str]) -> None:
    render_section_header(
        "Batch Classification",
        "Classify Waste Images in a Batch",
        "Upload multiple images to classify waste categories in a single workflow.",
    )
    st.caption("ResNet50 and EfficientNetB0 · Garbage Classification dataset · 12 waste categories")

    c_mod, c_up = st.columns([1.0, 2.0])
    default_idx = models.index("ResNet50") if "ResNet50" in models else 0
    model = c_mod.selectbox("Classification model", models, index=default_idx, key="batch_model")
    uploads = c_up.file_uploader("Upload multiple images", type=IMAGE_EXTENSIONS, accept_multiple_files=True, key="batch_uploads")

    if not uploads:
        st.markdown(
            '<div class="sw-card" style="text-align:center; padding:44px 24px;">'
            '<strong>Select two or more images to begin batch analysis</strong>'
            '<p class="sw-muted" style="margin-top:6px;">Results include per-image predictions, confidence scores, latency, and downloadable CSV reports.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    if st.button(f"Analyze {len(uploads)} Images", type="primary", use_container_width=True, key="batch_run"):
        progress = st.progress(0, text="Processing images in bounded batches…")
        try:
            def update(done: int, total: int) -> None:
                progress.progress(done / total, text=f"Processed {done} of {total}")

            rows = batch_service.classify(uploads, model, progress=update)
            for row in rows:
                analytics.record(model, "batch", row)

            frame = pd.DataFrame(
                [
                    {
                        "Image": r.get("filename"),
                        "Predicted Class": r.get("predicted_class"),
                        "Confidence": r.get("confidence"),
                        "Inference Time (ms)": r.get("inference_ms_per_image"),
                        "Status": r.get("status"),
                        "Error": r.get("error", ""),
                    }
                    for r in rows
                ]
            )
            ok = [r for r in rows if r["status"] == "ok"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Processed", len(rows))
            c2.metric("Failures", len(rows) - len(ok))
            c3.metric("Avg Confidence", f"{sum(r['confidence'] for r in ok) / len(ok):.1%}" if ok else "—")
            c4.metric("Avg Inference", f"{sum(r['inference_ms_per_image'] for r in ok) / len(ok):.2f} ms" if ok else "—")

            if ok:
                st.caption("Predicted class distribution")
                st.bar_chart(pd.Series([r["predicted_class"] for r in ok]).value_counts())

            st.dataframe(frame, use_container_width=True, hide_index=True)
            st.download_button("Download Results CSV", frame.to_csv(index=False), "classification_results.csv", "text/csv")
        except Exception as exc:
            st.error(f"Batch classification failed: {exc}")
