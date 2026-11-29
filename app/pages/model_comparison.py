from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.config import DETECTION_MODEL_DIR, MODEL_DIR, RESULTS_DIR
from app.ui.components import render_section_header


def render(comparison, analytics=None) -> None:
    render_section_header(
        "Model Intelligence",
        "Evaluation Benchmarks & Runtime Telemetry",
        "Actual held-out test metrics, per-class performance, and application request analytics.",
    )

    tab_cls, tab_det, tab_rt = st.tabs([
        "Classification (Held-Out Test)",
        "Object Detection (Held-Out Test)",
        "Runtime Telemetry",
    ])

    with tab_cls:
        metrics = comparison.metrics()
        per_class = comparison.per_class()
        if metrics.empty:
            st.warning("Saved classification comparison metrics are unavailable.")
        else:
            st.caption("Evaluated on the fixed held-out test split (2,351 images across 12 waste categories).")
            cls_rows = []
            for model_key, label in (("resnet50", "ResNet50"), ("efficientnet_b0", "EfficientNetB0")):
                json_path = MODEL_DIR / f"{model_key}_test_metrics.json"
                extra = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else {}
                row = metrics.loc[model_key] if model_key in metrics.index else {}
                cls_rows.append(
                    {
                        "Model": label,
                        "Accuracy": extra.get("accuracy", row.get("accuracy")),
                        "Macro Precision": extra.get("macro_precision"),
                        "Macro Recall": extra.get("macro_recall"),
                        "Macro F1": extra.get("macro_f1", row.get("macro_f1")),
                        "Weighted F1": extra.get("weighted_f1", row.get("weighted_f1")),
                        "GPU Inference (ms/img)": row.get("test_gpu_ms_per_image"),
                        "Model Size (MB)": row.get("model_size_mb"),
                    }
                )
            cls_table = pd.DataFrame(cls_rows)
            st.dataframe(cls_table.style.format(precision=4, na_rep="—"), use_container_width=True, hide_index=True)

            c_chart1, c_chart2 = st.columns(2)
            with c_chart1:
                st.caption("Accuracy & Macro F1")
                st.bar_chart(cls_table.set_index("Model")[["Accuracy", "Macro F1"]])
            with c_chart2:
                st.caption("Model Size (MB)")
                st.bar_chart(cls_table.set_index("Model")[["Model Size (MB)"]])

            saved_chart = RESULTS_DIR / "comparison" / "model_metrics_comparison.png"
            if saved_chart.exists():
                with st.expander("Saved classification benchmark chart"):
                    st.image(str(saved_chart), caption="Held-out test metrics comparison")

            if not per_class.empty:
                with st.expander("Per-class classification metrics (12 classes)"):
                    st.dataframe(per_class, use_container_width=True, hide_index=True)

            cm1, cm2 = st.columns(2)
            for col, model_key in zip((cm1, cm2), ("resnet50", "efficientnet_b0")):
                with col:
                    img = MODEL_DIR / f"{model_key}_test_confusion_matrix.png"
                    if img.exists():
                        st.image(str(img), caption=f"{model_key.replace('_', ' ').title()} Test Confusion Matrix")
                    curve = MODEL_DIR / f"{model_key}_training_curves.png"
                    if curve.exists():
                        st.image(str(curve), caption=f"{model_key.replace('_', ' ').title()} Training Curves")

    with tab_det:
        det_metrics = comparison.detection_metrics()
        det_summary = comparison.detection_summary()
        if det_metrics.empty:
            st.warning("Saved detection comparison metrics are unavailable.")
        else:
            selected = det_summary.get("selected_model", "yolo11s")
            st.caption(f"Evaluated on the held-out TACO test split (150 images, 494 boxes, 60 classes). Selected default: {selected.upper()}.")
            st.dataframe(det_metrics.style.format(precision=4), use_container_width=True, hide_index=True)

            d_c1, d_c2 = st.columns(2)
            with d_c1:
                st.caption("Held-Out Test mAP50 vs mAP50-95")
                st.bar_chart(det_metrics.set_index("model")[["test_map50", "test_map50_95"]])
            with d_c2:
                st.caption("Held-Out Test Precision vs Recall")
                st.bar_chart(det_metrics.set_index("model")[["test_precision", "test_recall"]])

            model_choice = st.selectbox("Per-class held-out test AP (60 TACO categories)", ["yolo11s", "yolo11n"], key="intel_det_model")
            det_per_class = comparison.detection_per_class(model_choice)
            if not det_per_class.empty:
                st.dataframe(det_per_class, use_container_width=True, hide_index=True)

            for model_key in ("yolo11s", "yolo11n"):
                with st.expander(f"{model_key.upper()} Diagnostic Curves & Confusion Matrix"):
                    eval_dir = DETECTION_MODEL_DIR / f"{model_key}_test_eval"
                    train_dir = DETECTION_MODEL_DIR / model_key
                    g1, g2 = st.columns(2)
                    for idx, (img_path, caption) in enumerate(
                        (
                            (eval_dir / "confusion_matrix_normalized.png", f"{model_key.upper()} Normalized Test Confusion Matrix"),
                            (eval_dir / "BoxPR_curve.png", f"{model_key.upper()} Test PR Curve"),
                            (eval_dir / "BoxF1_curve.png", f"{model_key.upper()} Test F1 Curve"),
                            (train_dir / "results.png", f"{model_key.upper()} Training Curves"),
                        )
                    ):
                        if img_path.exists():
                            (g1 if idx % 2 == 0 else g2).image(str(img_path), caption=caption)

    with tab_rt:
        if analytics is None:
            st.info("Runtime analytics service is unavailable.")
            return
        data = analytics.records()
        if data.empty:
            st.info("No runtime inference requests recorded yet. Uploaded media is never stored.")
            return
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Total Requests", len(data))
        r2.metric("Successful", int((data.status == "ok").sum()))
        r3.metric("Failed", int((data.status != "ok").sum()))
        r4.metric("Avg Latency", f"{data.inference_ms.mean():.2f} ms" if data.inference_ms.notna().any() else "—")

        rc1, rc2 = st.columns(2)
        with rc1:
            st.caption("Requests by Model")
            st.bar_chart(data.groupby("model").size())
        with rc2:
            ok_rows = data[data.status == "ok"]
            if not ok_rows.empty and ok_rows.predicted_class.notna().any():
                st.caption("Top Predicted Classes")
                st.bar_chart(ok_rows.groupby("predicted_class").size())
        st.dataframe(data, use_container_width=True, hide_index=True)
