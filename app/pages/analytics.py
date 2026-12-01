import json

import pandas as pd
import streamlit as st

from app.config import DETECTION_RESULTS_DIR, MODEL_DIR


def render(analytics):
    st.title("Model Intelligence & Performance Analytics")
    st.subheader("Classification model evaluation")
    rows = []
    for model in ("resnet50", "efficientnet_b0"):
        path = MODEL_DIR / f"{model}_test_metrics.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "Model": model,
                    "Accuracy": data.get("accuracy"),
                    "Macro F1": data.get("macro_f1"),
                    "Weighted F1": data.get("weighted_f1"),
                    "Test images": data.get("test_images"),
                }
            )
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Waste detection evaluation · TACO")
    det_comp = DETECTION_RESULTS_DIR / "model_comparison.csv"
    if det_comp.exists():
        st.dataframe(pd.read_csv(det_comp), width="stretch", hide_index=True)
    else:
        st.info("Detection evaluation summary not found.")

    st.caption("YOLO11s (COCO) uses official pretrained weights and is separate from the custom-trained TACO evaluation.")
    st.subheader("Application runtime analytics")
    data = analytics.records()
    if data.empty:
        st.info("No application prediction records yet. Requests are stored locally without uploaded image contents.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Requests", len(data))
    c2.metric("Successful", int((data.status == "ok").sum()))
    c3.metric("Failed", int((data.status != "ok").sum()))
    st.bar_chart(data.groupby("model").size())
    ok_rows = data[data.status == "ok"]
    if not ok_rows.empty and ok_rows.predicted_class.notna().any():
        st.bar_chart(ok_rows.groupby("predicted_class").size())
    if data.inference_ms.notna().any():
        st.metric("Average inference time", f"{data.inference_ms.mean():.2f} ms")
    st.dataframe(data, width="stretch", hide_index=True)
